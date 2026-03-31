-- Add 'review' to agent_outputs.output_type ENUM
-- Required for Riku (code reviewer) added to the pipeline in the autonomous decision loop.
-- Run from the orchester project root: mysql -u root -p orchester < db/migrations/006_add_review_output_type.sql

USE orchester;

ALTER TABLE agent_outputs
    MODIFY COLUMN output_type
        ENUM('architecture','code','schema','config','spec','security','qa','debug','decision','review')
        NOT NULL;
