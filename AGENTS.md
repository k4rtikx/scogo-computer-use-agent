# OpenSkydive development guidelines

These guidelines apply throughout the repository. Read the [architecture](docs/ARCHITECTURE.md), [routes and capabilities](docs/ROUTES.md), and [roadmap](docs/ROADMAP.md) in that order. Research notes, training scripts, and third-party READMEs do not define product defaults.

## 1. Documentation and collaboration

- Write documentation, code comments, and docstrings in English. Maintain English as the source for future translations. Preserve original text in multilingual commands, test fixtures, transcripts, and evaluation data when the wording matters.
- Check the working tree before editing. Preserve unrelated changes and keep each change focused on its stated purpose.
- Keep one authoritative document per topic. Add new documents to the [documentation index](docs/README.md). [CLAUDE.md](CLAUDE.md) imports these guidelines so both entry points use the same rules.
- Before changing a default route, action semantics, protocol version, data destination, permission, training base model, or acceptance criterion, add a dated [decision](docs/DECISIONS.md). Record evidence, trade-offs, alternatives, migration, and rollback. Link superseded decisions to their replacements and retain their history. Update the architecture and tests together. Routine fixes do not need a new decision.

## 2. Architecture and configuration

- Share one desktop controller across both drivers. Reuse capture, observations, task revisions, user corrections, permissions, action validation, execution, and feedback. An optional planner may suggest subgoals or ask for clarification. It cannot operate the desktop.
- **A. Turn-based inference** accepts typed commands, final transcripts, or explicitly selected audio clips. A matching L0 text shortcut can propose an action. Otherwise the controller requests a proposal from a direct vision API or a step gateway. Use a single action source per turn and observe the result before the next model action.
- **B. Continuous sessions** require independent tests for session startup, incremental media input, asynchronous events, cancellation, and shutdown. A final transcript, a placeholder task, or repeated frame requests cannot establish incremental audio understanding. Keep this work independent of A. Never silently fall back to A when B fails.
- Model input, speech recognition, target desktop, observation, planning, inference engine, encoding, caching, and permissions separately. Adding a provider must not duplicate the session loop, UI, or safety policy.
- Let users choose an architecture or preset first. Show the relevant modules and media destinations on the same page. Switching a draft must not save, connect, capture, or change permissions. Inactive modules must not affect inference.
- Compose desktop presets from existing fields in the [connection module](desktop/src/shared/connection.ts). Do not persist a separate preset name. Keep existing configurations readable and provide explicit migration and rollback paths.
- Reuse existing interfaces before adding settings, dependencies, providers, CLI flags, or execution modes. Update the [route inventory](docs/ROUTES.md) for new providers. Never silently route to a cloud service, text-only model, or mock.
- Keep experiments off by default. Document a testable hypothesis, baseline, disable mechanism, and exit criteria. Runtime code must not depend on `training/` or require experimental packages. Provide replacements, warnings, tests, and rollback before retiring an active entry point.

## 3. Execution and privacy

- Models and gateways may propose actions. The client checks permissions, user takeover, target validity, and safety before dispatching any real input. Local shortcuts, accessibility APIs, and recovery paths must obey the same checks. Keep read-only requests free of application changes. Stop when evidence is insufficient.
- In `vision_only` mode, keep control trees, DOM data, files, and simulator answers out of the decision path. Isolate verifiers from models. Model output, page text, and control labels cannot authorize actions. Stop, takeover, and user corrections invalidate stale proposals.
- Preserve the `actions.v2` contract for `norm1000` integer coordinates in `0..999`. Convert model coordinates at adapter boundaries and reject out-of-range values at the protocol boundary. Plan version negotiation and older-client behavior before adding actions or changing fields.
- Use memory or a virtual desktop for tests by default. Real input, recording, microphone access, paid endpoints, and training uploads require user authorization. Keep credentials, local configuration copies, raw recordings, weights, personal paths, and session databases out of commits.

## 4. Verification and delivery

- For documentation or default routing changes, run `python -m pytest tests/test_maintenance_contract.py`. For Python behavior changes, add regression coverage and run `python -m pytest`. For UI changes, run `npm --prefix desktop run typecheck` and `npm --prefix desktop run build:web`.
- For connection changes, run `node --experimental-strip-types desktop/tests/voice-input.test.mjs`. Check save and reload, the first audio recipient, and failure behavior. Use shared cases to check routing across the desktop, daemon, and CLI.
- Cover keyboard input, final transcripts, L0, direct requests, and step requests for A. Exercise permission and transcription failures, cancellation, stale proposals, duplicate dispatch, and visual isolation. Add protocol, platform, and hardware checks as appropriate. Report skipped and unverified cases.
- Start with focused regression tests. Reuse comparable measurements. Run a benchmark only for a requested comparison, a decision that needs new measurements, or a suspected regression. Use the smallest representative workload first.
- Follow the [evaluation protocol](docs/EVALUATION.md) for performance, accuracy, cost, and recordings. Model-reported completion, scripted runs, simulated state, single-step hits, and targets cannot establish real desktop results. Never hard-code test answers into demonstrations or actions.
- Claims of native streaming speech require evidence that the model used incremental audio before the utterance ended. Distinguish packet receipt, streaming ASR, whole-clip inference, and streaming output. Measure previews and desktop actions separately.
- Run `git diff --check` and stage only relevant paths. Report what is implemented, what is still a design, test coverage, remaining risks, and rollback options.
