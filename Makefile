.PHONY: up health smoke-model seed index rebuild-memory test test-rag test-agent test-memory observe eval compare load \
        release-check release-smoke release-check-llm release-switch switch-profile candidate-gate down clean

CONFIG ?= baseline
REPEATS ?= 2
EVAL_ARGS ?=
CONCURRENCY ?= 4
ATTEMPTS ?= reports/quality-attempts.jsonl
REVIEWS ?= reports/quality-reviews.json

up:
	@python3 tools/local_tokens.py
	docker compose up --build --wait

health:
	@stack=0; model=0; \
	docker compose exec -T app python -m nimbusdesk.checks http http://127.0.0.1:8000/health || stack=$$?; \
	docker compose exec -T app python -m nimbusdesk.checks model || model=$$?; \
	test $$stack -eq 0 && test $$model -eq 0

smoke-model:
	docker compose exec -T app python -m nimbusdesk.checks model --smoke

seed: index
	docker compose exec -T nimbusdesk python -m nimbusdesk.domain_store

index:
	docker compose exec -T app python -m nimbusdesk.rag /data/knowledge.jsonl

rebuild-memory:
	docker compose exec -T app python -m nimbusdesk.memory

test:
	docker compose up -d --wait db
	docker compose run --build --rm -T --no-deps -e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT= app python -m unittest discover -s tests -v

test-rag:
	docker compose up -d --wait db
	docker compose run --build --rm -T --no-deps -e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT= -e RAG_REAL_EMBEDDINGS=1 app python -m unittest discover -s tests -p test_rag.py -v

test-agent:
	docker compose up -d --wait db
	docker compose run --build --rm -T --no-deps -e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT= -e AGENT_REAL_OLLAMA=1 app python -m unittest discover -s tests -p test_agent.py -v

test-memory:
	docker compose up -d --wait db
	docker compose run --build --rm -T --no-deps -e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT= -e MEMORY_REAL_OLLAMA=1 app python -m unittest discover -s tests -p test_memory.py -v

observe:
	@docker compose build app >&2
	@docker compose run --rm -T --no-deps -e PYTHONPATH=/app:/app/tests app python -m trace_probe

eval compare:
	@docker compose build app >&2
	@docker compose run --rm -T --no-deps -e PYTHONPATH=/app:/app/tests -v "$(CURDIR)/data:/eval-data:ro" \
		-v "$(CURDIR)/config:/eval-config:ro" app python -m quality_eval \
		--config $(if $(filter compare,$@),both,$(CONFIG)) --repeats $(REPEATS) $(EVAL_ARGS)

load:
	@docker compose build app >&2
	@docker compose run --rm -T --no-deps -e PYTHONPATH=/app:/app/tests \
		-v "$(CURDIR)/config:/eval-config:ro" app python -m load_benchmark --config $(CONFIG) --concurrency $(CONCURRENCY)

release-check:
	$(MAKE) test
	$(MAKE) release-smoke

release-smoke:
	@docker compose up -d --wait db >&2
	@docker compose run --build --rm -T --no-deps -e PYTHONPATH=/app:/app/tests \
		-e OTEL_EXPORTER_OTLP_TRACES_ENDPOINT= app python -m unittest -v \
		test_domain.DomainAPI.test_ticket_access_matrix \
		test_agent.AgentContracts.test_chat_edits_only_the_proposal_of_that_dialog \
		test_memory.MemoryContracts.test_memory_is_private_in_search_context_and_crud \
		test_memory.MemoryContracts.test_memory_update_and_deletion_filter_stale_vectors_and_history \
		test_reliability.StreamingReliability.test_confirm_retries_lost_http_response_with_same_key

release-check-llm:
	$(MAKE) test-agent
	$(MAKE) test-memory
	$(MAKE) compare REPEATS=1 EVAL_ARGS='--datasets cases_eval.jsonl --case-id eval-18 --verify-proposal-update'
	$(MAKE) release-switch

release-switch:
	@docker compose build app >&2
	@docker compose run --rm -T --no-deps -e PYTHONPATH=/app:/app/tests app python -m release_probe

switch-profile:
	@case "$(CONFIG)" in baseline|candidate) ;; *) echo "Use CONFIG=baseline or CONFIG=candidate" >&2; exit 2 ;; esac
	NIMBUSDESK_PROFILE="$(CONFIG)" docker compose up --build --no-deps --wait app

candidate-gate:
	@python3 tools/score_quality.py "$(ATTEMPTS)" --reviews "$(REVIEWS)" --require-candidate

down:
	docker compose down

clean:
	docker compose down --volumes
