from contextlib import contextmanager
import os
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo


@contextmanager
def isolated_database(template=None):
    admin_dsn = os.environ["DATABASE_URL"]
    database = f"nimbusdesk_test_{uuid4().hex}"
    with psycopg.connect(admin_dsn, autocommit=True) as db:
        command = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database))
        if template is not None:
            command += sql.SQL(" TEMPLATE {}").format(sql.Identifier(template))
        db.execute(command)
    try:
        yield make_conninfo(admin_dsn, dbname=database)
    finally:
        with psycopg.connect(admin_dsn, autocommit=True) as db:
            db.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(database)))
