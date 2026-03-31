CREATE TABLE IF NOT EXISTS yoru_conversations (
    id          CHAR(36)     NOT NULL PRIMARY KEY,
    telegram_chat_id BIGINT  NOT NULL,
    role        ENUM('user', 'assistant') NOT NULL,
    content     TEXT         NOT NULL,
    created_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_yoru_conv_chat (telegram_chat_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
