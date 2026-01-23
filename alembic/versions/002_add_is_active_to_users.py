"""Add is_active column to users table if missing

Revision ID: 002
Revises: 001
Create Date: 2026-01-18 10:15:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '002'
down_revision = '001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Add is_active column if it doesn't exist
    op.add_column('users', sa.Column('is_active', sa.Boolean(), 
                                      nullable=False, 
                                      server_default='true'))


def downgrade() -> None:
    op.drop_column('users', 'is_active')
