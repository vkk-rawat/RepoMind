-- Runs once, when the Postgres container's data volume is first created.
-- The test suite uses a separate database so it never touches development data.
CREATE DATABASE repomind_test OWNER repomind;
