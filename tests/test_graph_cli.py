import os
import unittest
from unittest.mock import patch

from qnow.cli import _config_from_args, build_parser
from qnow.server import ServerConfig


class GraphRouteFlags(unittest.TestCase):
    def test_default_and_overrides(self):
        parser = build_parser()
        for command in ("run", "ask", "gen", "serve"):
            argv = [command] if command == "serve" else [command, "Hello"]
            for env, flag, expected in (
                (None, [], True),
                (None, ["--no-graph-route"], False),
                ("0", [], False),
                ("1", [], True),
                ("0", ["--graph-route"], True),
                ("1", ["--no-graph-route"], False),
            ):
                with self.subTest(command=command, env=env, flag=flag), patch.dict(os.environ):
                    if env is None:
                        os.environ.pop("QNOW_GRAPH_ROUTE", None)
                    else:
                        os.environ["QNOW_GRAPH_ROUTE"] = env
                    config = _config_from_args(parser.parse_args(argv + flag))
                    self.assertIs(config.graph_route, expected)
                    self.assertIs(ServerConfig().graph_route, env != "0")
