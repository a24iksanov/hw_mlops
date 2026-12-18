import os
from uuid import UUID

import httpx
from pydantic import BaseModel, ValidationError

from nimbusdesk.service import Confirmation, Proposal, ProposalEdit, Ticket
from nimbusdesk.reliability import BudgetExceeded, RequestBudget, request_json


class DomainError(RuntimeError):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


class DomainClient:
    def __init__(self, bearer_token: str, deadline_timeout: float | None = None, budget: RequestBudget | None = None) -> None:
        self.url = os.environ["NIMBUSDESK_URL"].rstrip("/")
        self.token = bearer_token
        timeout = float(os.environ["NIMBUSDESK_TIMEOUT_SECONDS"])
        self.timeout = min(timeout, deadline_timeout) if deadline_timeout is not None else timeout
        self.budget = budget

    def request(self, method: str, path: str, result: type[BaseModel],
                body: BaseModel | None = None, key: str | None = None):
        headers = {"Authorization": f"Bearer {self.token}"}
        if key is not None:
            headers["Idempotency-Key"] = key
        try:
            response = request_json(
                method, f"{self.url}{path}", headers=headers,
                json=body.model_dump(mode="json") if body is not None else None,
                timeout=self.timeout, budget=self.budget or RequestBudget(), upstream="nimbusdesk",
                retry_enabled=method == "GET" or key is not None,
            )
            return response.status_code, result.model_validate(response.json())
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            code = {401: "unauthorized", 403: "forbidden", 404: "not_found", 409: "conflict", 422: "invalid_arguments"}
            raise DomainError(status if status in code else 502, code.get(status, "domain_unavailable")) from error
        except (httpx.RequestError, ValidationError, ValueError) as error:
            raise DomainError(502, "domain_unavailable") from error
        except BudgetExceeded as error:
            if self.budget is not None:
                raise
            raise DomainError(504, "domain_timeout") from error

    def create_ticket(self, proposal_id: UUID, confirmation: Confirmation, key: str) -> tuple[int, Ticket]:
        return self.request("POST", f"/ticket-proposals/{proposal_id}/confirm", Ticket, confirmation, key)

    def edit(self, proposal_id: UUID, draft: ProposalEdit) -> Proposal:
        _, proposal = self.request("PUT", f"/ticket-proposals/{proposal_id}", Proposal, draft)
        return proposal

    def get_proposal(self, proposal_id: UUID) -> Proposal:
        _, proposal = self.request("GET", f"/ticket-proposals/{proposal_id}", Proposal)
        return proposal
