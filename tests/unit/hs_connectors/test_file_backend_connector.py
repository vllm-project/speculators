"""The file backend serves with SuffixHiddenStatesConnector unless asked not to."""

import argparse

from hs_connectors.transfer import FileBackend


def _launch_args(*argv):
    parser = argparse.ArgumentParser()
    FileBackend.add_launch_args(parser)
    return parser.parse_args(list(argv))


def test_file_backend_defaults_to_the_suffix_connector():
    config = FileBackend.build_kv_transfer_config(_launch_args())
    assert config == {
        "kv_connector": "SuffixHiddenStatesConnector",
        "kv_connector_module_path": "hs_connectors.suffix_hidden_states_connector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"shared_storage_path": "/tmp/hidden_states"},
    }


def test_stock_connector_flag():
    config = FileBackend.build_kv_transfer_config(
        _launch_args("--stock-hidden-states-connector", "--hidden-states-path", "/x")
    )
    assert config == {
        "kv_connector": "ExampleHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"shared_storage_path": "/x"},
    }
