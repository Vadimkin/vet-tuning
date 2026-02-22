"""
Database connection and conversation retrieval module.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import psycopg
from psycopg.rows import dict_row


@dataclass
class Message:
    """Represents a single message in a conversation."""

    id: int
    conversation_id: str
    sender_type: str  # 'customer' or 'vet'
    content: str
    timestamp: datetime

    @property
    def is_vet(self) -> bool:
        """Check if message is from vet."""
        return self.sender_type.lower() == "vet"

    @property
    def is_customer(self) -> bool:
        """Check if message is from customer."""
        return self.sender_type.lower() == "customer"


@dataclass
class Conversation:
    """Represents a complete conversation with messages."""

    conversation_id: str
    messages: List[Message]

    @property
    def customer_messages(self) -> List[Message]:
        """Get only customer messages."""
        return [m for m in self.messages if m.is_customer]

    @property
    def vet_messages(self) -> List[Message]:
        """Get only vet messages."""
        return [m for m in self.messages if m.is_vet]

    def to_text(self) -> str:
        """Convert conversation to formatted text."""
        lines = []
        for msg in self.messages:
            role = "Клієнт" if msg.is_customer else "Ветеринар"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)


class DatabaseConnection:
    """Manages database connections and queries."""

    def __init__(self, connection_string: str):
        """
        Initialize database connection.

        Args:
            connection_string: PostgreSQL connection string
        """
        self.connection_string = connection_string
        self.conn: Optional[psycopg.Connection] = None

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def connect(self):
        """Establish database connection."""
        self.conn = psycopg.connect(self.connection_string, row_factory=dict_row)

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def get_conversations(
        self,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Conversation]:
        """
        Retrieve conversations from database.

        Args:
            limit: Maximum number of conversations to retrieve
            offset: Number of conversations to skip
            min_messages: Minimum number of messages per conversation

        Returns:
            List of Conversation objects
        """
        if not self.conn:
            raise RuntimeError(
                "Database connection not established. Call connect() first."
            )

        # This query assumes your table structure - adjust as needed
        query = """
            SELECT
            m.uuid,
            m.chat_id,
            CASE
                WHEN m.agent_id IS NULL THEN 'customer'
                ELSE 'vet'
                END as message_type,
            m.text,
            m.created_at
        FROM helpcrunch_chat_messages m
        JOIN helpcrunch_chat_agents ON m.chat_id = helpcrunch_chat_agents.chat_id
        JOIN helpcrunch_agents ON helpcrunch_chat_agents.agent_id = helpcrunch_agents.uuid
        WHERE helpcrunch_agents.role = 'agent'
          AND m.chat_id IN (
            SELECT DISTINCT m2.chat_id
            FROM helpcrunch_chat_messages m2
                     INNER JOIN helpcrunch_chat_agents hca ON m2.chat_id = hca.chat_id
                     INNER JOIN helpcrunch_agents ha ON hca.agent_id = ha.uuid
            WHERE ha.role = 'agent'
            ORDER BY m2.chat_id
            LIMIT %s OFFSET %s
        )
        ORDER BY m.chat_id, m.created_at
        """

        with self.conn.cursor() as cur:
            cur.execute(query, (limit or 999999, offset or 0))
            rows = cur.fetchall()

        # Group messages by conversation
        conversations_dict: Dict[str, List[Message]] = {}
        for row in rows:
            msg = Message(
                id=row["uuid"],
                conversation_id=str(row["chat_id"]),
                sender_type=row["message_type"],
                content=row["text"],
                timestamp=row["created_at"],
            )

            if msg.conversation_id not in conversations_dict:
                conversations_dict[msg.conversation_id] = []
            conversations_dict[msg.conversation_id].append(msg)

        # Create Conversation objects
        conversations = [
            Conversation(conversation_id=conv_id, messages=messages)
            for conv_id, messages in conversations_dict.items()
        ]

        return conversations

    def get_conversation_by_id(self, conversation_id: str) -> Optional[Conversation]:
        """
        Retrieve a specific conversation by ID.

        Args:
            conversation_id: The conversation ID to retrieve

        Returns:
            Conversation object or None if not found
        """
        if not self.conn:
            raise RuntimeError(
                "Database connection not established. Call connect() first."
            )

        query = """
            SELECT
                m.uuid,
                m.chat_id,
                CASE
                    WHEN m.agent_id IS NULL THEN 'customer'
                    ELSE 'vet'
                END as message_type,
                m.message_type,
                m.text,
                m.created_at
            FROM helpcrunch_chat_messages
            WHERE chat_id = %s
            ORDER BY timestamp
        """

        with self.conn.cursor() as cur:
            cur.execute(query, (conversation_id,))
            rows = cur.fetchall()

        if not rows:
            return None

        messages = [
            Message(
                id=row["uuid"],
                conversation_id=str(row["chat_id"]),
                sender_type=row["message_type"],
                content=row["text"],
                timestamp=row["created_at"],
            )
            for row in rows
        ]

        return Conversation(conversation_id=conversation_id, messages=messages)

    def get_conversation_count(self, min_messages: int = 3) -> int:
        """
        Get total count of conversations meeting criteria.

        Args:
            min_messages: Minimum number of messages per conversation

        Returns:
            Count of conversations
        """
        if not self.conn:
            raise RuntimeError(
                "Database connection not established. Call connect() first."
            )

        query = """
            SELECT COUNT(DISTINCT chat_id) as count
            FROM (
                SELECT hcm.chat_id, COUNT(*) as msg_count
                FROM public.helpcrunch_chat_messages hcm
                JOIN helpcrunch_chat_agents ON hcm.chat_id = helpcrunch_chat_agents.chat_id
                JOIN helpcrunch_agents ON helpcrunch_chat_agents.agent_id = helpcrunch_agents.uuid
                WHERE helpcrunch_agents.role = 'agent'
                GROUP BY hcm.chat_id
                HAVING COUNT(*) >= %s
            ) subq
        """

        with self.conn.cursor() as cur:
            cur.execute(query, (min_messages,))
            result = cur.fetchone()

        return result["count"] if result else 0


# NOTE: Adjust the table and column names above to match your actual database schema
# Common variations:
# - Table name: messages, chat_messages, conversations_messages
# - Columns: sender_type, role, user_type, is_vet, author_type
# - Content: content, message, text, body
# - Timestamp: timestamp, created_at, sent_at, message_time
