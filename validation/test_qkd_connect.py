import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, mock_open, patch


class QKDConnectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = MagicMock(name="QiskitRuntimeService")
        runtime = types.ModuleType("qiskit_ibm_runtime")
        runtime.QiskitRuntimeService = cls.service
        path = Path(__file__).parents[1] / "qkd_connect.py"
        spec = importlib.util.spec_from_file_location("qkd_connect_test", path)
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"qiskit_ibm_runtime": runtime}):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        self.service.reset_mock()
        self.service.side_effect = None

    def run_main(self, credentials):
        contents = json.dumps(credentials)
        with patch.object(Path, "open", mock_open(read_data=contents)):
            self.module.main()

    def test_valid_credentials_are_verified_before_the_named_save(self):
        self.run_main({"apikey": "  token  ", "crn": "  instance  "})
        account = {
            "channel": "ibm_quantum_platform",
            "token": "token",
            "instance": "instance",
        }
        self.assertEqual(self.service.mock_calls, [
            call(**account),
            call.save_account(
                **account, name=self.module.ACCOUNT_NAME, overwrite=True,
            ),
        ])

    def test_invalid_credentials_do_not_contact_the_service(self):
        cases = (
            ["not an object"],
            {"crn": "instance"},
            {"apikey": "token", "crn": 1},
        )
        for credentials in cases:
            with self.subTest(credentials=credentials):
                self.service.reset_mock()
                with self.assertRaises(ValueError):
                    self.run_main(credentials)
                self.service.assert_not_called()
                self.service.save_account.assert_not_called()

    def test_duplicate_fields_stop_before_authentication(self):
        cases = (
            '{"apikey": "first", "apikey": "second"}',
            '{"apikey": "token", "crn": "instance", "crn": null}',
        )
        for contents in cases:
            with self.subTest(contents=contents):
                self.service.reset_mock()
                with patch.object(Path, "open", mock_open(read_data=contents)):
                    with self.assertRaisesRegex(ValueError, "^apikey[.]json contains duplicate fields$"):
                        self.module.main()
                self.assertEqual(self.service.mock_calls, [])

    def test_failed_authentication_does_not_overwrite_the_account(self):
        self.service.side_effect = RuntimeError("authentication failed")
        with self.assertRaisesRegex(RuntimeError, "authentication failed"):
            self.run_main({"apikey": "token"})
        self.service.assert_called_once_with(
            channel="ibm_quantum_platform", token="token", instance=None,
        )
        self.service.save_account.assert_not_called()


if __name__ == "__main__":
    unittest.main()
