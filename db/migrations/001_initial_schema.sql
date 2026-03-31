-- Yami — Initial Schema

CREATE TABLE IF NOT EXISTS projects (
    id              CHAR(36)        NOT NULL PRIMARY KEY,
    name            VARCHAR(255)    NOT NULL,
    description     TEXT,
    status          ENUM('pending','running','paused','awaiting_approval','completed','failed') NOT NULL DEFAULT 'pending',
    iteration       TINYINT         NOT NULL DEFAULT 0,
    max_iterations  TINYINT         NOT NULL DEFAULT 5,
    telegram_chat_id BIGINT         NOT NULL,
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS tasks (
    id              CHAR(36)        NOT NULL PRIMARY KEY,
    project_id      CHAR(36)        NOT NULL,
    parent_task_id  CHAR(36)        NULL,
    title           VARCHAR(500)    NOT NULL,
    description     TEXT,
    assigned_agent  ENUM('yoru','akira','kaito','hana','ren','sora','yuki','yosu','kiro','shin','kurai') NOT NULL,
    status          ENUM('queued','running','completed','failed','blocked') NOT NULL DEFAULT 'queued',
    stage           ENUM('decomposition','architecture','approval','kurai_gate','execution','security','qa','iteration','done') NOT NULL,
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (parent_task_id) REFERENCES tasks(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS agent_runs (
    id                  CHAR(36)        NOT NULL PRIMARY KEY,
    task_id             CHAR(36)        NOT NULL,
    project_id          CHAR(36)        NOT NULL,
    agent_name          VARCHAR(50)     NOT NULL,
    model_used          VARCHAR(100)    NOT NULL,
    prompt_tokens       INT             NULL,
    completion_tokens   INT             NULL,
    duration_ms         INT             NULL,
    confidence_score    DECIMAL(4,3)    NULL,
    status              ENUM('running','completed','failed') NOT NULL DEFAULT 'running',
    error_message       TEXT            NULL,
    started_at          DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at        DATETIME        NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_inputs (
    id          CHAR(36)    NOT NULL PRIMARY KEY,
    run_id      CHAR(36)    NOT NULL,
    payload     JSON        NOT NULL,
    created_at  DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_outputs (
    id              CHAR(36)    NOT NULL PRIMARY KEY,
    run_id          CHAR(36)    NOT NULL,
    output_type     ENUM('architecture','code','schema','config','spec','security','qa','debug','decision') NOT NULL,
    payload         JSON        NOT NULL,
    confidence_score DECIMAL(4,3) NULL,
    created_at      DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS messages (
    id          CHAR(36)    NOT NULL PRIMARY KEY,
    project_id  CHAR(36)    NOT NULL,
    role        ENUM('user','yoru','system') NOT NULL,
    content     TEXT        NOT NULL,
    created_at  DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);
