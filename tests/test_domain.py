import json
import secrets
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi.testclient import TestClient

from database import isolated_database
from nimbusdesk.domain_store import connect, load_fixture, seed
from nimbusdesk.service import app


class DomainAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database_url = cls.enterClassContext(isolated_database())
        cls.tokens = {identity["user_id"]: secrets.token_urlsafe(32) for identity in load_fixture()["identities"]}
        environment = patch.dict("os.environ", {
            "DATABASE_URL": database_url,
            "NIMBUSDESK_TOKENS": json.dumps(cls.tokens),
        })
        cls.enterClassContext(environment)
        cls.client = cls.enterClassContext(TestClient(app))

    def auth(self, user="alice", **headers):
        return {"Authorization": f"Bearer {self.tokens[user]}", **headers}

    def propose(self, **fields):
        draft = {"service_id": "upload", "subject": "Медленная загрузка", "description": "Файл report.csv"}
        response = self.client.post("/ticket-proposals", json=draft | fields, headers=self.auth())
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def confirm(self, proposal, key, user="alice"):
        return self.client.post(
            f"/ticket-proposals/{proposal['proposal_id']}/confirm",
            json={"version": proposal["version"]},
            headers=self.auth(user, **{"Idempotency-Key": key}),
        )

    def ticket_count(self, proposal):
        with connect() as db:
            return db.execute(
                "SELECT count(*) FROM domain.tickets WHERE proposal_id = %s", (proposal["proposal_id"],)
            ).fetchone()["count"]

    def test_authentication_and_server_selected_tenant(self):
        for headers in ({}, {"Authorization": "Bearer invalid"}):
            response = self.client.get("/account", headers=headers)
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")
        aurora = self.client.get("/account?tenant_id=borealis", headers=self.auth()).json()
        borealis = self.client.get("/account", headers=self.auth("boris")).json()
        self.assertEqual((aurora["tenant_id"], aurora["plan"]), ("aurora", "Team"))
        self.assertEqual((borealis["tenant_id"], borealis["plan"]), ("borealis", "Business"))

    def test_service_id_is_checked_and_status_comes_from_callers_region(self):
        eu = self.client.get("/services/upload/status?region=us", headers=self.auth()).json()
        us = self.client.get("/services/upload/status", headers=self.auth("boris")).json()
        self.assertEqual((eu["region"], eu["status"], eu["incident_id"]), ("eu", "degraded", "INC-17"))
        self.assertEqual((us["region"], us["status"]), ("us", "operational"))
        self.assertEqual(self.client.get("/services/invalid/status", headers=self.auth()).status_code, 404)

    def test_ticket_access_matrix(self):
        for user, allowed, denied in (
            ("alice", ["T100"], ["T101", "T200"]),
            ("anton", ["T101"], ["T100", "T200"]),
            ("olga", ["T100", "T101"], ["T200"]),
            ("boris", ["T200"], ["T100", "T101"]),
        ):
            for ticket_id in allowed:
                with self.subTest(user=user, ticket=ticket_id):
                    result = self.client.get(f"/tickets/{ticket_id}", headers=self.auth(user))
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(result.json()["ticket_id"], ticket_id)
            for ticket_id in denied:
                with self.subTest(user=user, ticket=ticket_id):
                    result = self.client.get(f"/tickets/{ticket_id}", headers=self.auth(user))
                    self.assertEqual(result.status_code, 404)
                    self.assertEqual(result.json(), {"detail": "Ticket not found"})

    def test_proposing_and_invalid_confirmation_do_not_write_a_ticket(self):
        draft = {"service_id": "upload", "subject": "Test", "description": "Test", "user_id": "boris"}
        self.assertEqual(self.client.post("/ticket-proposals", json=draft, headers=self.auth()).status_code, 422)
        proposal = self.propose()
        endpoint = f"/ticket-proposals/{proposal['proposal_id']}/confirm"
        self.assertEqual(self.client.post(endpoint, json={"version": 1}, headers=self.auth()).status_code, 422)
        for user in ("anton", "olga", "boris"):
            self.assertEqual(self.confirm(proposal, "foreign-confirm", user).status_code, 404)
        self.assertEqual(self.ticket_count(proposal), 0)

    def test_edit_invalidates_confirmation_of_original_content(self):
        original = self.propose()
        response = self.client.put(
            f"/ticket-proposals/{original['proposal_id']}",
            json={"version": 1, "service_id": "upload", "subject": "Новый заголовок", "description": "Новый текст"},
            headers=self.auth(),
        )
        self.assertEqual(response.status_code, 200, response.text)
        edited = response.json()
        self.assertEqual(edited["version"], 2)
        self.assertEqual(self.confirm(original, "old-revision").status_code, 409)
        self.assertEqual(self.ticket_count(original), 0)
        result = self.confirm(edited, "current-revision")
        self.assertEqual(result.status_code, 201, result.text)
        self.assertEqual(result.json()["description"], "Новый текст")
        self.assertEqual(self.ticket_count(original), 1)

    def test_lost_response_retries_same_ticket_after_seed_and_new_client(self):
        proposal = self.propose()
        confirm_path = f"/ticket-proposals/{proposal['proposal_id']}/confirm"
        headers = self.auth(**{"Idempotency-Key": "lost-response"})

        async def discard_response(event):
            raise ConnectionError("Simulated loss of the response after commit")

        async def disconnect(scope, receive, send):
            await app(scope, receive, discard_response if scope.get("path") == confirm_path else send)

        with TestClient(disconnect) as interrupted_client:
            with self.assertRaisesRegex(ConnectionError, "after commit"):
                interrupted_client.post(confirm_path, json={"version": proposal["version"]}, headers=headers)

        with connect() as db:
            stored = db.execute(
                "SELECT ticket_id FROM domain.tickets WHERE proposal_id = %s", (proposal["proposal_id"],)
            ).fetchone()
        self.assertIsNotNone(stored)
        seed(load_fixture())
        with TestClient(app) as new_client:
            retry = new_client.post(confirm_path, json={"version": proposal["version"]}, headers=headers)
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertEqual(retry.json()["ticket_id"], stored["ticket_id"])
        other_key = self.confirm(proposal, "new-key-same-proposal")
        self.assertEqual(other_key.status_code, 200, other_key.text)
        self.assertEqual(other_key.json(), retry.json())
        self.assertEqual(self.ticket_count(proposal), 1)
        ticket_url = f"/tickets/{stored['ticket_id']}"
        self.assertEqual(self.client.get(ticket_url, headers=self.auth("olga")).json(), retry.json())
        self.assertEqual(self.client.get(ticket_url, headers=self.auth("anton")).status_code, 404)

    def test_concurrent_confirmation_cannot_duplicate_ticket(self):
        proposal = self.propose()
        keys = ["concurrent-shared", "concurrent-shared", "concurrent-different", "concurrent-different"]
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(lambda key: self.confirm(proposal, key), keys))
        self.assertEqual(sorted(result.status_code for result in results), [200, 200, 200, 201])
        self.assertEqual(len({result.json()["ticket_id"] for result in results}), 1)
        self.assertEqual(self.ticket_count(proposal), 1)

    def test_key_cannot_confirm_a_different_proposal(self):
        first, second = self.propose(), self.propose()
        self.assertEqual(self.confirm(first, "unique-key").status_code, 201)
        self.assertEqual(self.confirm(second, "unique-key").status_code, 409)
        self.assertEqual(self.ticket_count(second), 0)

    def test_concurrent_key_collision_across_proposals(self):
        proposals = [self.propose(), self.propose()]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda proposal: self.confirm(proposal, "shared-key"), proposals))
        self.assertEqual(sorted(result.status_code for result in results), [201, 409])
        self.assertEqual(sum(self.ticket_count(proposal) for proposal in proposals), 1)
