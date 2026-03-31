-- Migration 005: Self-learning knowledge base
-- Stores facts extracted from conversations and projects so agents grow smarter over time.

CREATE TABLE IF NOT EXISTS orchester_knowledge (
    id                CHAR(36)     NOT NULL PRIMARY KEY,
    category          ENUM('user_pref','tech_pattern','project_lesson','agent_learning','communication') NOT NULL,
    agent             VARCHAR(50)  NULL,           -- NULL = global; agent key = agent-specific
    topic             VARCHAR(255) NOT NULL,        -- e.g. "backend_framework", "communication_style"
    fact              TEXT         NOT NULL,        -- e.g. "CEO prefers Clean Architecture in .NET"
    confidence        FLOAT        DEFAULT 0.8,
    source_project_id CHAR(36)     NULL,
    created_at        DATETIME     DEFAULT CURRENT_TIMESTAMP,
    updated_at        DATETIME     DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_ok_category (category),
    INDEX idx_ok_agent    (agent),
    INDEX idx_ok_topic    (topic)
);

-- Structured key/value profile — persists facts about who the CEO is
CREATE TABLE IF NOT EXISTS ceo_profile (
    key_name   VARCHAR(100) NOT NULL PRIMARY KEY,
    value      TEXT         NOT NULL,
    updated_at DATETIME     DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);
