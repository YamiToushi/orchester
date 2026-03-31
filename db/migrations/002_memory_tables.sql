-- Yami — Memory & Gate Tables

CREATE TABLE IF NOT EXISTS agent_memory (
    id              CHAR(36)        NOT NULL PRIMARY KEY,
    project_id      CHAR(36)        NOT NULL,
    agent_name      VARCHAR(50)     NOT NULL,
    memory_key      VARCHAR(255)    NOT NULL,
    memory_value    JSON            NOT NULL,
    ttl_seconds     INT             NULL,
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    expires_at      DATETIME        NULL,
    UNIQUE KEY uq_project_agent_key (project_id, agent_name, memory_key),
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS kurai_decisions (
    id          CHAR(36)    NOT NULL PRIMARY KEY,
    project_id  CHAR(36)    NOT NULL,
    run_id      CHAR(36)    NOT NULL,
    decision    ENUM('approved','rejected','conditional') NOT NULL,
    rationale   TEXT        NOT NULL,
    conditions  JSON        NULL,
    created_at  DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS security_findings (
    id              CHAR(36)        NOT NULL PRIMARY KEY,
    project_id      CHAR(36)        NOT NULL,
    run_id          CHAR(36)        NOT NULL,
    severity        ENUM('critical','high','medium','low','info') NOT NULL,
    category        VARCHAR(100)    NOT NULL,
    description     TEXT            NOT NULL,
    affected_file   VARCHAR(500)    NULL,
    line_number     INT             NULL,
    remediation     TEXT            NULL,
    is_blocking     TINYINT(1)      NOT NULL DEFAULT 0,
    resolved        TINYINT(1)      NOT NULL DEFAULT 0,
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sandbox_executions (
    id          CHAR(36)    NOT NULL PRIMARY KEY,
    project_id  CHAR(36)    NOT NULL,
    run_id      CHAR(36)    NOT NULL,
    container_id VARCHAR(100) NULL,
    exit_code   INT         NULL,
    stdout      MEDIUMTEXT  NULL,
    stderr      MEDIUMTEXT  NULL,
    duration_ms INT         NULL,
    created_at  DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE
);
