from unittest.mock import patch

import pytest


@pytest.mark.parametrize("enabled", [False, True])
def test_page_cache_override_is_opt_in(monkeypatch, enabled):
    from hcu_sglang.environ import register_envs
    register_envs()
    from hcu_sglang.layers import engram
    from sglang.srt.plugins.hook_registry import HookRegistry

    monkeypatch.setenv("SGLANG_HCU_DSV41_KEEP_CHECKPOINT_CACHE", str(int(enabled)))
    with patch.object(engram, "is_hcu", return_value=True), patch.object(HookRegistry, "register") as reg:
        engram.register_hooks()
    hooks = [c for c in reg.call_args_list if c.args[0].endswith(".drop_checkpoint_page_cache")]
    assert len(hooks) == int(enabled)
    if enabled:
        with patch("os.posix_fadvise") as drop:
            assert hooks[0].args[1]() == (0, 0)
            drop.assert_not_called()
