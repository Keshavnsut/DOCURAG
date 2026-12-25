from logging.config import fileConfig
import ssl

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.config import get_settings
from app.db import metadata
from app.db import _normalize_url

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

settings = get_settings()
direct_url = settings.database_url_unpooled.get_secret_value().strip() if settings.database_url_unpooled else ""
if not direct_url:
    raise RuntimeError("DATABASE_URL_UNPOOLED is required to run schema migrations safely.")
config.set_main_option("sqlalchemy.url", _normalize_url(direct_url).replace("%", "%%"))
target_metadata = metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        connect_args={"ssl_context": ssl.create_default_context(), "timeout": 10},
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
