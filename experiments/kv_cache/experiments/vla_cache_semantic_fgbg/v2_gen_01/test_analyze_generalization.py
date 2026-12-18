import unittest
from analyze_generalization import analyze


class GeneralizationTests(unittest.TestCase):
    def test_matched_task_cluster_bootstrap_and_exclusion(self):
        data={}
        for suite in ("libero_spatial","libero_object","libero_goal","libero_10"):
            for task in range(10):
                states=range(5)
                for state in states:
                    outcomes={"F0-Original":(task+state)%2==0,"V0-Cache":(task+state)%2==0,"V2-E3-Gripper":(task+state)%2==0}
                    for arm,success in outcomes.items():
                        data[(suite,task,state,arm)]={"suite":suite,"task_id":task,"initial_state_id":state,
                            "arm":arm,"success":success,"episode_status":"complete","policy_decisions":10,
                            "episode_wall_seconds":1.,"control_hz":10.,"checkpoint":"sha","unnorm_key":suite}
        with __import__("tempfile").TemporaryDirectory() as td:
            summary=analyze(data,__import__("pathlib").Path(td),require_complete=True)
            self.assertEqual(summary["complete_episodes"],600)
            self.assertEqual(summary["unique_scenarios"],200)
            self.assertEqual(len(summary["paired_comparisons"]),3)
            self.assertEqual(summary["paired_comparisons"][0]["wins"],0)
            self.assertEqual(summary["paired_comparisons"][0]["losses"],0)
            self.assertEqual(summary["sensitivity_excluding_prior_spatial_regression_tasks"][0]["scenario_count"],185)


if __name__=="__main__": unittest.main()
