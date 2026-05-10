import tempfile
import unittest

from robotlog_explorer.agent import RobotLogAgent
from robotlog_explorer.importers import generate_synthetic_dataset, index_path
from robotlog_explorer.storage import LocalStore
from robotlog_explorer.tools import QuerySafetyError, RobotLogTools, validate_readonly_sql


class SafetyTests(unittest.TestCase):
    def make_schema(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = LocalStore(tmp.name)
        store.init()
        return RobotLogTools(store).list_schema()

    def test_blocks_destructive_sql(self):
        schema = self.make_schema()
        with self.assertRaises(QuerySafetyError):
            validate_readonly_sql("DROP TABLE episodes", schema)
        with self.assertRaises(QuerySafetyError):
            validate_readonly_sql("SELECT * FROM episodes; DELETE FROM episodes", schema)

    def test_allows_select_with_limit(self):
        schema = self.make_schema()
        sql = validate_readonly_sql("SELECT * FROM episodes", schema, limit=5)
        self.assertIn("LIMIT 5", sql)

    def test_blocks_unbounded_telemetry(self):
        schema = self.make_schema()
        with self.assertRaises(QuerySafetyError):
            validate_readonly_sql("SELECT * FROM telemetry", schema)

    def test_indexes_synthetic_and_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = generate_synthetic_dataset(f"{tmp}/logs", episodes=12)
            store = LocalStore(f"{tmp}/workspace")
            store.init()
            index_path(store, logs)
            self.assertEqual(store.counts()["episodes"], 12)
            result = RobotLogAgent(store).ask("Compare grasp success rates between policy v2.1 and v2.3")
            self.assertIn("Metric comparison", result["answer"])
            self.assertGreaterEqual(result["row_count"], 2)

    def test_plan_review_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = generate_synthetic_dataset(f"{tmp}/logs", episodes=12)
            store = LocalStore(f"{tmp}/workspace")
            store.init()
            index_path(store, logs)
            agent = RobotLogAgent(store)

            stopped = agent.create_plan("Compare grasp_success by policy")
            self.assertEqual(stopped["status"], "pending")
            self.assertIn("diagram", stopped)
            self.assertEqual(agent.stop_plan(stopped["plan_id"])["status"], "stopped")
            blocked = agent.run_plan(stopped["plan_id"])
            self.assertIn("stopped", blocked["error"])

            approved = agent.create_plan("Compare grasp_success by policy")
            result = agent.run_plan(approved["plan_id"])
            self.assertEqual(result["status"], "executed")
            self.assertGreaterEqual(result["row_count"], 2)


if __name__ == "__main__":
    unittest.main()
