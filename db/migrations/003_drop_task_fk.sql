-- Drop FK constraint on agent_runs.task_id
-- Agents create runs without going through the tasks table, so the FK is not needed.
ALTER TABLE agent_runs DROP FOREIGN KEY agent_runs_ibfk_1;
ALTER TABLE agent_runs MODIFY task_id CHAR(36) NULL;

-- Also drop FK on agent_inputs.run_id and agent_outputs.run_id names may vary
-- Rebuild them safely:
ALTER TABLE agent_inputs DROP FOREIGN KEY agent_inputs_ibfk_1;
ALTER TABLE agent_inputs ADD CONSTRAINT fk_agent_inputs_run
    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE;

ALTER TABLE agent_outputs DROP FOREIGN KEY agent_outputs_ibfk_1;
ALTER TABLE agent_outputs ADD CONSTRAINT fk_agent_outputs_run
    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE;
