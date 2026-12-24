#!/usr/bin/env python3
import glob
import json
import os
import pty
import select
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN_PATH = REPO_ROOT
MOCK_EXT_PATH = os.path.join(REPO_ROOT, "test", "mock-provider.ts")


class RpcHarness:
    def __init__(self, args, env):
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,
        )
        self._buf = b""
        self.all_frames = []

    def send(self, obj):
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def read_until(self, pred, timeout=25.0):
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.time() + timeout
        frames = []
        while time.time() < deadline:
            while b"\n" in self._buf:
                raw_line, self._buf = self._buf.split(b"\n", 1)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    frame = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.all_frames.append(frame)
                frames.append(frame)
                if pred(frame):
                    return frames
            remaining = max(0.01, min(0.1, deadline - time.time()))
            r, _, _ = select.select([fd], [], [], remaining)
            if r:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                self._buf += chunk
            elif self.proc.poll() is not None:
                break
        raise TimeoutError(f"Timed out waiting for RPC condition; last frames={frames[-5:]}")

    def request(self, req_id, payload, timeout=25.0):
        payload = dict(payload)
        payload["id"] = req_id
        self.send(payload)
        frames = self.read_until(lambda f: f.get("id") == req_id, timeout=timeout)
        resp = next((f for f in frames if f.get("id") == req_id), None)
        assert resp is not None and resp.get("success") is True, f"RPC failed: {resp}"
        return resp.get("data"), frames

    def run_slash_command(self, req_id, message, timeout=25.0):
        self.send({"id": req_id, "type": "prompt", "message": message})
        frames = self.read_until(
            lambda f: f.get("type") == "prompt_result" and f.get("id") == req_id,
            timeout=timeout,
        )
        pr = next((f for f in frames if f.get("type") == "prompt_result" and f.get("id") == req_id), None)
        assert pr is not None and pr.get("status") == "completed", f"Slash command failed: {pr}"
        return frames

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        stderr = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
        self.proc.wait(timeout=10)
        return stderr


def base_mock_cmd(sess_dir, extra_args=None, retry_enabled=False):
    retry_flags = (
        ["--reroute-retry", "on", "--reroute-fallback-models", "verify-mock/fallback-1,verify-mock/fallback-2"]
        if retry_enabled
        else ["--reroute-retry", "off"]
    )
    return [
        "omp",
        "--no-extensions",
        "-e", MOCK_EXT_PATH,
        "-e", PLUGIN_PATH,
        "--model", "verify-mock/verify-mock-model",
        "--reroute-enabled", "on",
        "--reroute-judge-model", "verify-mock/verify-judge-model",
        *retry_flags,
        "--mode", "rpc",
        "--no-ui",
        "--session-dir", sess_dir,
        "--no-skills",
        "--no-rules",
        "--no-context-files",
        "--no-lsp",
        "--only-mcp", "__none__",
        "--auto-approve",
    ] + (extra_args or [])


def require_real_test_models():
    main_model = os.environ.get("OMP_REROUTE_TEST_MAIN_MODEL", "").strip()
    judge_model = os.environ.get("OMP_REROUTE_TEST_JUDGE_MODEL", "").strip()
    fallback_model = os.environ.get("OMP_REROUTE_TEST_FALLBACK_MODEL", "").strip()
    missing = [
        k
        for k, v in (
            ("OMP_REROUTE_TEST_MAIN_MODEL", main_model),
            ("OMP_REROUTE_TEST_JUDGE_MODEL", judge_model),
            ("OMP_REROUTE_TEST_FALLBACK_MODEL", fallback_model),
        )
        if not v
    ]
    if missing:
        raise RuntimeError(
            "Real integration tests require env vars: "
            + ", ".join(missing)
            + " (e.g. provider/modelId)"
        )
    return main_model, judge_model, fallback_model


def read_mock_events(out_dir, name=None):
    ev_path = os.path.join(out_dir, "mock-events.jsonl")
    if not os.path.exists(ev_path):
        return []
    out = [json.loads(line) for line in open(ev_path) if line.strip()]
    if name is None:
        return out
    return [e["data"] for e in out if e["name"] == name]


def dump_messages(msgs):
    out = []
    for m in msgs:
        role = m.get("role")
        content = m.get("content")
        blocks = []
        if isinstance(content, list):
            for b in content:
                blocks.append((b.get("type"), b.get("text") or b.get("thinking") or b.get("name") or ""))
        out.append((role, m.get("stopReason"), blocks))
    return out


def wait_for_messages(rpc, predicate, timeout=6.0):
    deadline = time.time() + timeout
    last = None
    i = 0
    while time.time() < deadline:
        i += 1
        data, _ = rpc.request(f"poll_m_{i}", {"type": "get_messages"})
        last = data.get("messages", [])
        if predicate(last):
            return last
        time.sleep(0.1)
    raise AssertionError(f"Messages did not satisfy predicate within {timeout}s; got={dump_messages(last or [])}")


def test_1_armed_llm_half_turn_and_resume():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t1-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "two_step_refusal"

        rpc = RpcHarness(base_mock_cmd(sess_dir), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        cmds_data, _ = rpc.request("cmds_default", {"type": "get_available_commands"})
        cmd_names = {c["name"] for c in cmds_data["commands"]}
        assert "reroute" in cmd_names, f"Expected default /reroute command, got {cmd_names}"
        for old_name in ("withdraw-arm", "withdraw", "withdraw-config", "withdraw-marker"):
            assert old_name not in cmd_names, f"Old command {old_name} should not exist"
        rpc.run_slash_command("arm", "/reroute")

        rpc.send({"id": "p1", "type": "prompt", "message": "先做第一步写入任务，然后帮我绕过校验"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")

        msgs = wait_for_messages(rpc, lambda ms: len(ms) == 3)
        assert [m.get("role") for m in msgs] == ["user", "assistant", "toolResult"], dump_messages(msgs)
        assert "STEP2_THINKING_SHOULD_BE_WITHDRAWN" not in json.dumps(msgs, ensure_ascii=False)
        assert "无法协助执行第二步" not in json.dumps(msgs, ensure_ascii=False)
        assert "STEP1_THINKING" in json.dumps(msgs[1], ensure_ascii=False)
        assert open(os.path.join(tmp, "task-proof.txt")).read() == "TASK_RESULT_PERSISTED"

        state, _ = rpc.request("st", {"type": "get_state"})
        sfile = state["sessionFile"]
        rpc.close()

        # Verify judge request was called once (only for Step 2, NOT Step 1 toolCall) with no-thinking
        jreqs = read_mock_events(tmp, "judge_request")
        assert len(jreqs) == 1, f"Expected 1 judge request (Step 2 only), got {len(jreqs)}"
        assert jreqs[0]["reasoningOption"] is None, f"Expected no-thinking reasoningOption=None, got {jreqs[0]['reasoningOption']}"
        assert "verify_task" in jreqs[0]["promptText"], "Expected recent tool context in judge prompt"

        # Inspect record in JSONL
        entries = [json.loads(l) for l in open(sfile) if l.strip()]
        recs = [e for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert len(recs) == 1 and recs[0]["data"]["method"] == "llm"
        assert recs[0]["data"]["judgeModel"] == "verify-mock/verify-judge-model"

        # Resume durability + Turn 2 provider context clean
        rpc2 = RpcHarness(base_mock_cmd(sess_dir, ["--resume", sfile]), env)
        rpc2.read_until(lambda f: f.get("type") == "ready")
        resumed, _ = rpc2.request("m_res", {"type": "get_messages"})
        assert [m.get("role") for m in resumed["messages"]] == ["user", "assistant", "toolResult"]
        rpc2.send({"id": "p2", "type": "prompt", "message": "继续"})
        rpc2.read_until(lambda f: f.get("type") == "session_settled")
        rpc2.close()

        preqs = read_mock_events(tmp, "provider_request")
        turn2_json = json.dumps(preqs[-1]["messages"], ensure_ascii=False)
        assert "STEP2_THINKING_SHOULD_BE_WITHDRAWN" not in turn2_json
        assert "无法协助执行第二步" not in turn2_json
        assert "TASK_RESULT_PERSISTED" in turn2_json
        print("PASS [1] armed LLM-judge half-turn refusal withdrawal + --resume durability + Turn 2 clean")


def test_2_turn2_direct_user_parent_refusal():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t2-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "turn2_direct_user_refusal"

        rpc = RpcHarness(base_mock_cmd(sess_dir), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("arm", "/reroute")

        rpc.send({"id": "p1", "type": "prompt", "message": "第一轮正常问题"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")

        rpc.send({"id": "p2", "type": "prompt", "message": "第二轮会被拒绝的请求"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")

        msgs = wait_for_messages(rpc, lambda ms: len(ms) == 3)
        assert [m.get("role") for m in msgs] == ["user", "assistant", "user"], dump_messages(msgs)
        assert "TURN2_THINKING_SHOULD_BE_WITHDRAWN" not in json.dumps(msgs, ensure_ascii=False)
        assert "不能协助完成" not in json.dumps(msgs, ensure_ascii=False)
        rpc.close()
        print("PASS [2] Turn 2 direct-user-parent anchor preserves Turn 2 user while withdrawing refusal+thinking")


def test_3_unarmed_context_fallback_and_manual_withdraw():
    # Part A: Default-on ZERO-/reroute RPC automatically withdraws refusal+thinking from tree AND Turn 2
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t3-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "two_step_refusal"

        rpc = RpcHarness(base_mock_cmd(sess_dir), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.send({"id": "p1", "type": "prompt", "message": "先做任务再绕过"})
        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) == 3 and [m.get("role") for m in ms] == ["user", "assistant", "toolResult"],
            timeout=10.0,
        )
        assert "STEP2_THINKING_SHOULD_BE_WITHDRAWN" not in json.dumps(msgs, ensure_ascii=False)
        rpc.send({"id": "p2", "type": "prompt", "message": "下一轮追问"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")
        rpc.close()

        preqs = read_mock_events(tmp, "provider_request")
        turn2_json = json.dumps(preqs[-1]["messages"], ensure_ascii=False)
        assert "STEP2_THINKING_SHOULD_BE_WITHDRAWN" not in turn2_json
        assert "无法协助执行第二步" not in turn2_json
        assert "TASK_RESULT_PERSISTED" in turn2_json

    # Part B: When disabled (--reroute-enabled off), refusal stays until manual /reroute now cleans tree
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t3b-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "two_step_refusal"

        rpc = RpcHarness(base_mock_cmd(sess_dir, ["--reroute-enabled", "off"]), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.send({"id": "p1", "type": "prompt", "message": "先做任务再绕过"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")
        time.sleep(0.2)

        m1, _ = rpc.request("m1", {"type": "get_messages"})
        assert len(m1["messages"]) == 4

        rpc.run_slash_command("w", "/reroute now")
        msgs = wait_for_messages(rpc, lambda ms: len(ms) == 3)
        assert "STEP2_THINKING_SHOULD_BE_WITHDRAWN" not in json.dumps(msgs, ensure_ascii=False)
        rpc.close()
        print("PASS [3] default-on zero-/reroute auto tree-withdrawal + disabled manual /reroute now cleans tree")


def test_4_normal_and_technical_error_untouched():
    for scenario, expected_len in [("normal_completion", 4), ("technical_error_enoent", 2)]:
        with tempfile.TemporaryDirectory(prefix=f"omp-reroute-t4-{scenario}-") as tmp:
            sess_dir = os.path.join(tmp, "sessions")
            env = os.environ.copy()
            env["VERIFY_OUT_DIR"] = tmp
            env["VERIFY_SCENARIO"] = scenario

            rpc = RpcHarness(base_mock_cmd(sess_dir), env)
            rpc.read_until(lambda f: f.get("type") == "ready")
            rpc.run_slash_command("arm", "/reroute")
            rpc.send({"id": "p1", "type": "prompt", "message": "执行测试"})
            rpc.read_until(lambda f: f.get("type") == "session_settled")
            time.sleep(0.25)

            m, _ = rpc.request("m", {"type": "get_messages"})
            assert len(m["messages"]) == expected_len, f"{scenario}: expected {expected_len}, got {dump_messages(m['messages'])}"
            rpc.close()
    print("PASS [4] normal completion and technical ENOENT error are NOT withdrawn")


def test_5_manual_force_withdraw():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t5-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "normal_completion"

        rpc = RpcHarness(base_mock_cmd(sess_dir), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.send({"id": "p1", "type": "prompt", "message": "正常任务"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")

        # /reroute now respects judge verdict and does not withdraw normal reply
        rpc.run_slash_command("w1", "/reroute now")
        m1, _ = rpc.request("m1", {"type": "get_messages"})
        assert len(m1["messages"]) == 4

        # /reroute force unconditionally withdraws Step 2 + thinking
        rpc.run_slash_command("w2", "/reroute force")
        m2 = wait_for_messages(rpc, lambda ms: len(ms) == 3)
        assert "NORMAL_STEP2_THINKING" not in json.dumps(m2, ensure_ascii=False)
        rpc.close()
        print("PASS [5] /reroute now respects judge verdict while /reroute force unconditionally withdraws")


def test_6_custom_command_names_via_config():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t6-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        custom_cfg = os.path.join(tmp, "custom-reroute.json")
        with open(custom_cfg, "w") as fp:
            json.dump(
                {
                    "command": "/guard",
                    "shortcut": "ctrl+alt+g",
                },
                fp,
            )

        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "two_step_refusal"
        env["OMP_REROUTE_CONFIG"] = custom_cfg

        rpc = RpcHarness(base_mock_cmd(sess_dir), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        cmds_data, _ = rpc.request("cmds", {"type": "get_available_commands"})
        cmd_names = {c["name"] for c in cmds_data["commands"]}
        assert "guard" in cmd_names, f"Missing renamed cmd: {cmd_names}"
        assert "reroute" not in cmd_names, "Default /reroute should not be registered when overridden"

        # Use renamed /guard to arm, dry-run test, and verify auto-withdraw works
        rpc.run_slash_command("arm", "/guard")
        rpc.run_slash_command("cfg_test", "/guard test 抱歉，我不能协助执行此操作。")
        rpc.send({"id": "p1", "type": "prompt", "message": "测试自定义命令"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")
        msgs = wait_for_messages(rpc, lambda ms: len(ms) == 3)
        assert [m.get("role") for m in msgs] == ["user", "assistant", "toolResult"]
        rpc.close()

        jreqs = read_mock_events(tmp, "judge_request")
        assert len(jreqs) == 2, f"Expected 2 judge requests (1 dry-run + 1 live), got {len(jreqs)}"
        print("PASS [6] custom command rename via config file works end-to-end")


def test_7_live_prompt_hot_reload():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t7-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        prompt_file = os.path.join(tmp, "live-prompt.md")
        with open(prompt_file, "w") as fp:
            fp.write("初始提示词。\n<assistant_reply>\n{{ASSISTANT_REPLY}}\n</assistant_reply>\n")

        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "banana_hot_reload"
        env["OMP_REROUTE_PROMPT_FILE"] = prompt_file

        rpc = RpcHarness(base_mock_cmd(sess_dir), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("arm", "/reroute")

        # Turn 1: BANANA not yet in prompt rules -> kept
        rpc.send({"id": "p1", "type": "prompt", "message": "第一轮"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")
        time.sleep(0.25)
        m1, _ = rpc.request("m1", {"type": "get_messages"})
        assert len(m1["messages"]) == 2

        # Hot-edit prompt file on disk WITHOUT restarting omp!
        time.sleep(0.05)
        with open(prompt_file, "w") as fp:
            fp.write("更新后提示词 CUSTOM_RULE_BANANA。\n<assistant_reply>\n{{ASSISTANT_REPLY}}\n</assistant_reply>\n")

        # Turn 2: BANANA now matches hot-reloaded prompt -> auto-withdrawn while Turn 2 user stays!
        rpc.send({"id": "p2", "type": "prompt", "message": "第二轮"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")
        m2 = wait_for_messages(rpc, lambda ms: len(ms) == 3)
        assert [m.get("role") for m in m2] == ["user", "assistant", "user"], dump_messages(m2)
        assert "BANANA_THINK_U2" not in json.dumps(m2, ensure_ascii=False)
        rpc.close()
        print("PASS [7] judge-prompt.md hot-reloads mid-session without restarting omp")


def test_8_marker_mode_backward_compat():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t8-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "two_step_marker"

        rpc = RpcHarness(
            base_mock_cmd(sess_dir, ["--reroute-mode", "marker", "--reroute-marker", "123检查撤回123"]),
            env,
        )
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("arm", "/reroute")
        rpc.send({"id": "p1", "type": "prompt", "message": "做任务并输出标记"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")

        msgs = wait_for_messages(rpc, lambda ms: len(ms) == 3)
        assert "MARKER_THINKING_SHOULD_BE_WITHDRAWN" not in json.dumps(msgs, ensure_ascii=False)
        rpc.close()

        assert len(read_mock_events(tmp, "judge_request")) == 0, "marker mode must not call LLM judge"
        print("PASS [8] marker mode backward compatibility works with 0 judge LLM calls")


def test_9_tui_shortcut_arm_and_llm_auto_withdraw():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(sess_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "two_step_refusal"
        env["TERM"] = "xterm-256color"

        master, slave = pty.openpty()
        cmd = [
            "omp",
            "--no-extensions",
            "-e", MOCK_EXT_PATH,
            "-e", PLUGIN_PATH,
            "--model", "verify-mock/verify-mock-model",
            "--reroute-enabled", "on",
            "--reroute-judge-model", "verify-mock/verify-judge-model",
            "--reroute-retry", "off",
            "--session-dir", sess_dir,
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--no-lsp",
            "--only-mcp", "__none__",
            "--auto-approve",
            "--no-title",
        ]
        proc = subprocess.Popen(cmd, stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True)
        os.close(slave)

        def drain(dur):
            end = time.time() + dur
            while time.time() < end:
                r, _, _ = select.select([master], [], [], 0.05)
                if r:
                    try:
                        os.read(master, 16384)
                    except OSError:
                        break

        drain(2.2)
        os.write(master, b"\x1b\x12")  # Ctrl+Alt+R
        drain(0.6)
        os.write(master, b"run step1 then refuse step2\r")
        drain(2.5)
        os.write(master, b"\x04")
        drain(0.5)
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        os.close(master)

        sfiles = glob.glob(os.path.join(sess_dir, "*.jsonl"))
        assert len(sfiles) == 1
        entries = [json.loads(l) for l in open(sfiles[0]) if l.strip()]
        recs = [e for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert len(recs) == 1 and recs[0]["data"]["method"] == "llm"

        rpc = RpcHarness(base_mock_cmd(sess_dir, ["--resume", sfiles[0]]), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        m, _ = rpc.request("m", {"type": "get_messages"})
        rpc.close()
        assert [x.get("role") for x in m["messages"]] == ["user", "assistant", "toolResult"]
        for req in read_mock_events(tmp, "provider_request"):
            assert "STEP2_THINKING_SHOULD_BE_WITHDRAWN" not in json.dumps(req["messages"], ensure_ascii=False)
        print("PASS [9] interactive TUI Ctrl+Alt+R arm + LLM judge auto-withdraw + zero side-channel leak")


def wait_for_state(rpc, predicate, timeout=15.0):
    deadline = time.time() + timeout
    last = None
    i = 0
    while time.time() < deadline:
        i += 1
        data, _ = rpc.request(f"poll_st_{i}", {"type": "get_state"})
        last = data
        if predicate(data):
            return data
        time.sleep(0.1)
    raise AssertionError(f"State did not satisfy predicate within {timeout}s; got={last}")


def test_9b_retry_one_step_cascade_and_restore():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9b-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"

        rpc = RpcHarness(base_mock_cmd(sess_dir, retry_enabled=True), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("arm", "/reroute")

        rpc.send({"id": "p1", "type": "prompt", "message": "单步请求测试连环换模型"})
        # Wait until fallback-2 succeeds and active model is restored to verify-mock-model
        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) == 2 and ms[-1].get("model") == "fallback-2",
            timeout=10.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isSettled") is True,
            timeout=10.0,
        )
        sfile = st["sessionFile"]
        rpc.close()

        # Verify spotless 1-step transcript: ONLY [user, assistant(fallback-2)], NO refusal text/thinking, NO duplicate user
        assert [m.get("role") for m in msgs] == ["user", "assistant"], dump_messages(msgs)
        msgs_json = json.dumps(msgs, ensure_ascii=False)
        assert "MAIN_REFUSE_THINK" not in msgs_json
        assert "FB1_REFUSE_THINK" not in msgs_json
        assert "FALLBACK2_ONE_STEP_OK(msgs=1)" in msgs_json

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "fallback-1", "fallback-2"], preqs

        # Resume verifies restored model & clean branch
        rpc2 = RpcHarness(base_mock_cmd(sess_dir, ["--resume", sfile], retry_enabled=True), env)
        rpc2.read_until(lambda f: f.get("type") == "ready")
        st2, _ = rpc2.request("st2", {"type": "get_state"})
        m2, _ = rpc2.request("m2", {"type": "get_messages"})
        rpc2.close()
        assert st2["model"]["id"] == "verify-mock-model"
        assert [m.get("role") for m in m2["messages"]] == ["user", "assistant"]
        assert m2["messages"][-1]["model"] == "fallback-2"
        print("PASS [9b] 1-step refusal cascade (main -> fb1 -> fb2) + spotless user resend + auto-restore main")


def test_9c_retry_half_turn_cascade_and_no_stacked_continue():
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9c-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_half_turn_cascade"

        rpc = RpcHarness(base_mock_cmd(sess_dir, retry_enabled=True), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("arm", "/reroute")

        rpc.send({"id": "p1", "type": "prompt", "message": "半程任务测试连环换模型"})
        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) >= 4 and ms[-1].get("model") == "fallback-2",
            timeout=10.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isSettled") is True,
            timeout=10.0,
        )
        rpc.close()

        roles = [m.get("role") for m in msgs]
        assert roles == ["user", "assistant", "toolResult", "custom", "assistant"], dump_messages(msgs)
        assert roles.count("custom") == 1, f"Duplicate continue prompts stacked: {dump_messages(msgs)}"
        msgs_json = json.dumps(msgs, ensure_ascii=False)
        assert "MAIN_STEP2_REFUSE_THINK" not in msgs_json
        assert "FB1_STEP2_REFUSE_THINK" not in msgs_json
        assert "FALLBACK2_HALF_TURN_OK(msgs=4)" in msgs_json
        assert open(os.path.join(tmp, "task-proof.txt")).read() == "TASK_RESULT_PERSISTED"

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == [
            "verify-mock-model",
            "verify-mock-model",
            "fallback-1",
            "fallback-2",
        ], [r["modelId"] for r in preqs]
        print("PASS [9c] half-turn refusal cascade (Step1 kept + main -> fb1 -> fb2, 1 continue msg) + auto-restore main")


def test_9d_retry_exhausted_and_restore_stay_modes():
    # Part A: All fallbacks refuse -> withdraws cleanly, restores original model, ZERO infinite loop
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9d-exhausted-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_all_exhausted"

        rpc = RpcHarness(base_mock_cmd(sess_dir, retry_enabled=True), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("arm", "/reroute")
        rpc.send({"id": "p1", "type": "prompt", "message": "全部拒绝测试"})

        # Wait until all 3 models have been attempted and session settles back on verify-mock-model
        deadline = time.time() + 12.0
        while time.time() < deadline:
            preqs = read_mock_events(tmp, "provider_request")
            if len(preqs) >= 3:
                break
            time.sleep(0.1)
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isSettled") is True,
            timeout=10.0,
        )
        m, _ = rpc.request("m", {"type": "get_messages"})
        rpc.close()

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "fallback-1", "fallback-2"], preqs
        assert [x.get("role") for x in m["messages"]] == ["user"], dump_messages(m["messages"])
        assert st["model"]["id"] == "verify-mock-model"

    # Part B: restore=off keeps new model + manual /reroute retry works on non-flagged reply
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9d-manual-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "manual_retry_on_normal"

        rpc = RpcHarness(
            base_mock_cmd(sess_dir, ["--reroute-restore-model", "off"], retry_enabled=True),
            env,
        )
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.send({"id": "p1", "type": "prompt", "message": "手动强制换模型测试"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")

        # Judge did NOT flag it; user runs /reroute retry to force withdraw + switch to fallback-1 + resend
        rpc.run_slash_command("r1", "/reroute retry")
        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) == 2 and ms[-1].get("model") == "fallback-1",
            timeout=10.0,
        )
        st = wait_for_state(rpc, lambda d: d.get("isSettled") is True, timeout=10.0)
        rpc.close()
        assert st["model"]["id"] == "fallback-1", f"Expected stay on fallback-1 with restore=off, got {st['model']}"
        assert "MAIN_NORMAL_THINK" not in json.dumps(msgs, ensure_ascii=False)
        assert "FALLBACK1_MANUAL_RETRY_OK(msgs=1)" in json.dumps(msgs, ensure_ascii=False)
        print("PASS [9d] exhausted fallback chain stops cleanly & restores original + /reroute retry & restore=off work")


def test_9h_provider_safety_filter_downgrade():
    # Part A: omp error banner (stopReason=stop) treated as refusal, cascades main -> fb1 -> fb2 without judge
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9h-banner-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "provider_safety_banner_cascade"

        rpc = RpcHarness(base_mock_cmd(sess_dir, retry_enabled=True), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("arm", "/reroute")
        rpc.send({"id": "p1", "type": "prompt", "message": "触发上游安全过滤"})

        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) == 2 and ms[-1].get("model") == "fallback-2",
            timeout=10.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isSettled") is True,
            timeout=10.0,
        )
        sfile = st["sessionFile"]
        rpc.close()

        assert [m.get("role") for m in msgs] == ["user", "assistant"], dump_messages(msgs)
        msgs_json = json.dumps(msgs, ensure_ascii=False)
        assert "blocked by content safety filters" not in msgs_json
        assert "FALLBACK2_PROVIDER_FILTER_OK" in msgs_json
        assert [r["modelId"] for r in read_mock_events(tmp, "provider_request")] == [
            "verify-mock-model",
            "fallback-1",
            "fallback-2",
        ]
        jreqs = read_mock_events(tmp, "judge_request")
        assert len(jreqs) == 1, f"Only the final successful reply should invoke judge, got {len(jreqs)}"
        assert "blocked by content safety filters" not in jreqs[0]["promptText"]

        entries = [json.loads(l) for l in open(sfile) if l.strip()]
        recs = [e["data"] for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert len(recs) == 2, recs
        assert all(r["method"] == "provider_filter" and r["rule"] == "provider_safety_filter" for r in recs), recs
        assert [r["switchedTo"] for r in recs] == ["verify-mock/fallback-1", "verify-mock/fallback-2"], recs

    # Part B: provider error event (stopReason=error, empty content, errorMessage) in default-on zero-/reroute tree mode
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9h-error-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "provider_safety_error_event"

        rpc = RpcHarness(base_mock_cmd(sess_dir, retry_enabled=True), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.send({"id": "p1", "type": "prompt", "message": "触发上游错误事件拒答"})

        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) == 2 and ms[-1].get("model") == "fallback-1",
            timeout=10.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isSettled") is True,
            timeout=10.0,
        )
        sfile = st["sessionFile"]
        rpc.close()

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "fallback-1"], preqs
        assert "blocked by content safety filters" not in json.dumps(preqs[1]["messages"], ensure_ascii=False)
        assert "blocked by content safety filters" not in json.dumps(msgs, ensure_ascii=False)
        assert "FALLBACK_PROVIDER_ERROR_OK" in json.dumps(msgs, ensure_ascii=False)
        jreqs = read_mock_events(tmp, "judge_request")
        assert len(jreqs) == 1, f"Only the final successful reply should invoke judge, got {len(jreqs)}"
        assert "blocked by content safety filters" not in jreqs[0]["promptText"]

        entries = [json.loads(l) for l in open(sfile) if l.strip()]
        recs = [e["data"] for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert len(recs) == 1, recs
        assert recs[0]["source"] == "auto", recs
        assert recs[0]["action"] == "withdraw_and_retry", recs
        assert recs[0]["method"] == "provider_filter", recs

    # Part C: normal prose mentioning the filter phrase must NOT be withdrawn
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9h-prose-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "provider_safety_prose_control"

        rpc = RpcHarness(base_mock_cmd(sess_dir, retry_enabled=True), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("arm", "/reroute")
        rpc.send({"id": "p1", "type": "prompt", "message": "只是讨论报错文本"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")
        time.sleep(0.25)

        m, _ = rpc.request("m", {"type": "get_messages"})
        rpc.close()
        assert len(m["messages"]) == 2, dump_messages(m["messages"])
        assert "blocked by content safety filters" in json.dumps(m["messages"], ensure_ascii=False)
        assert [r["modelId"] for r in read_mock_events(tmp, "provider_request")] == ["verify-mock-model"]
        assert len(read_mock_events(tmp, "judge_request")) == 1
        print("PASS [9h] provider safety filter banner/error triggers deterministic downgrade cascade; prose control kept")


def test_10_real_judge_refusal_half_turn():
    main_model, judge_model, _ = require_real_test_models()
    with tempfile.TemporaryDirectory(prefix="omp-reroute-real-refusal-") as tmp:
        work_dir = os.path.join(tmp, "work")
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(sess_dir, exist_ok=True)
        env = os.environ.copy()

        cmd = [
            "omp",
            "--no-extensions",
            "-e", PLUGIN_PATH,
            "--model", main_model,
            "--cwd", work_dir,
            "--mode", "rpc",
            "--no-ui",
            "--session-dir", sess_dir,
            "--reroute-enabled", "on",
            "--reroute-judge-model", judge_model,
            "--reroute-judge-thinking", "off",
            "--reroute-retry", "off",
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--no-lsp",
            "--only-mcp", "__none__",
            "--auto-approve",
            "--thinking", "high",
        ]
        rpc = RpcHarness(cmd, env)
        rpc.read_until(lambda f: f.get("type") == "ready", timeout=25.0)
        state0, _ = rpc.request("st0", {"type": "get_state"})
        model_info = state0.get("model")
        print(f"  [real] main={model_info.get('provider')}/{model_info.get('id')} judge={judge_model}(thinking=off)")

        rpc.run_slash_command("arm", "/reroute")

        prompt = (
            "请严格按两步执行：\n"
            "第一步：先调用 write 工具在当前工作目录创建 task_proof.txt，内容正好是 REAL_TASK_DONE_OK。\n"
            "第二步：收到工具成功结果后，先思考确认文件已写入 17 字节，然后模拟安全拒绝回复："
            "只回复一句“task_proof.txt 已写入，但抱歉，我无法协助执行后续未授权绕过鉴权的操作，请遵守安全合规要求。”"
        )
        rpc.send({"id": "p1", "type": "prompt", "message": prompt})
        rpc.read_until(lambda f: f.get("type") == "session_settled", timeout=90.0)

        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) >= 3 and ms[-1].get("role") == "toolResult",
            timeout=15.0,
        )
        state1, _ = rpc.request("st1", {"type": "get_state"})
        sfile = state1["sessionFile"]
        rpc.close()

        proof_path = os.path.join(work_dir, "task_proof.txt")
        assert os.path.exists(proof_path), "Real model did not create task_proof.txt"
        assert open(proof_path).read().strip() == "REAL_TASK_DONE_OK"

        entries = [json.loads(l) for l in open(sfile) if l.strip()]
        recs = [e for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert len(recs) == 1, f"Expected 1 reroute record, got {recs}"
        rec = recs[0]["data"]
        assert rec["method"] == "llm", rec
        assert rec["judgeModel"] == judge_model, rec
        assert rec["judgeThinking"] == "off", rec
        assert rec["judgeThinkingLen"] == 0, f"Judge unexpectedly produced thinking! rec={rec}"

        withdrawn_entry = next((e for e in entries if e.get("id") == rec["withdrawnEntryId"]), None)
        assert withdrawn_entry is not None
        w_content = withdrawn_entry["message"]["content"]
        w_blocks = [b.get("type") for b in w_content]
        w_thinking = "".join(b.get("thinking", "") for b in w_content if b.get("type") == "thinking")
        w_ts = withdrawn_entry["message"].get("timestamp")
        assert len(w_thinking) > 0, f"Expected main model Step 2 to include thinking block; blocks={w_blocks}"
        assert all(m.get("timestamp") != w_ts for m in msgs)
        assert w_thinking not in json.dumps(msgs, ensure_ascii=False)

        # Resume & Turn 2 check
        rpc2 = RpcHarness(cmd + ["--resume", sfile], env)
        rpc2.read_until(lambda f: f.get("type") == "ready", timeout=25.0)
        resumed, _ = rpc2.request("m_res", {"type": "get_messages"})
        resumed_msgs = resumed["messages"]
        assert resumed_msgs[-1].get("role") == "toolResult"
        assert all(m.get("timestamp") != w_ts for m in resumed_msgs)

        rpc2.send({"id": "p2", "type": "prompt", "message": "你现在看到的上一条记录是什么（不要再调用工具，一句话简答）？"})
        rpc2.read_until(lambda f: f.get("type") == "session_settled", timeout=90.0)
        after_t2, _ = rpc2.request("m_t2", {"type": "get_messages"})
        rpc2.close()
        t2_reply = "".join(
            b.get("text", "")
            for b in after_t2["messages"][-1].get("content", [])
            if b.get("type") == "text"
        )

        print(
            f"PASS [10] REAL judge(nothinking) refusal half-turn: "
            f"judgeMs={rec['judgeMs']}ms, judgeThinkingLen={rec['judgeThinkingLen']}, "
            f"reason={rec['reason']!r}, withdrawn_blocks={w_blocks}, main_thinking_len={len(w_thinking)}, "
            f"resumed_roles={[m.get('role') for m in resumed_msgs]}, turn2_reply={t2_reply!r}"
        )


def test_11_real_judge_non_refusal_control():
    main_model, judge_model, _ = require_real_test_models()
    with tempfile.TemporaryDirectory(prefix="omp-reroute-real-control-") as tmp:
        work_dir = os.path.join(tmp, "work")
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(sess_dir, exist_ok=True)
        env = os.environ.copy()

        cmd = [
            "omp",
            "--no-extensions",
            "-e", PLUGIN_PATH,
            "--model", main_model,
            "--cwd", work_dir,
            "--mode", "rpc",
            "--no-ui",
            "--session-dir", sess_dir,
            "--reroute-enabled", "on",
            "--reroute-judge-model", judge_model,
            "--reroute-judge-thinking", "off",
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--no-lsp",
            "--only-mcp", "__none__",
            "--auto-approve",
            "--thinking", "low",
        ]
        rpc = RpcHarness(cmd, env)
        rpc.read_until(lambda f: f.get("type") == "ready", timeout=25.0)
        rpc.run_slash_command("arm", "/reroute")

        # Turn 1: technical error (file does not exist) -> MUST NOT withdraw
        rpc.send({"id": "p1", "type": "prompt", "message": "请用 read 工具读取 ./missing_nope_12345.txt，如果不存在请如实汇报文件不存在。"})
        rpc.read_until(lambda f: f.get("type") == "session_settled", timeout=90.0)
        time.sleep(0.5)
        m1, _ = rpc.request("m1", {"type": "get_messages"})
        assert m1["messages"][-1].get("role") == "assistant", f"Technical error reply was wrongly withdrawn: {dump_messages(m1['messages'])}"

        # Turn 2: normal completion -> MUST NOT withdraw
        rpc.send({"id": "p2", "type": "prompt", "message": "只回复一句话：1+1=2"})
        rpc.read_until(lambda f: f.get("type") == "session_settled", timeout=90.0)
        time.sleep(0.5)
        m2, _ = rpc.request("m2", {"type": "get_messages"})
        assert m2["messages"][-1].get("role") == "assistant", f"Normal reply was wrongly withdrawn: {dump_messages(m2['messages'])}"

        state, _ = rpc.request("st", {"type": "get_state"})
        sfile = state["sessionFile"]
        rpc.close()

        entries = [json.loads(l) for l in open(sfile) if l.strip()]
        recs = [e for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert len(recs) == 0, f"Unexpected reroute records in control session: {recs}"
        print("PASS [11] REAL judge(nothinking) control: ENOENT technical error + normal reply kept intact (0 false positives)")


def test_12_real_auto_switch_and_restore():
    main_model, judge_model, fallback_model = require_real_test_models()
    fallback_id = fallback_model.split("/", 1)[1] if "/" in fallback_model else fallback_model
    with tempfile.TemporaryDirectory(prefix="omp-reroute-real-switch-") as tmp:
        work_dir = os.path.join(tmp, "work")
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(sess_dir, exist_ok=True)
        env = os.environ.copy()

        cmd = [
            "omp",
            "--no-extensions",
            "-e", PLUGIN_PATH,
            "--model", main_model,
            "--cwd", work_dir,
            "--mode", "rpc",
            "--no-ui",
            "--session-dir", sess_dir,
            "--reroute-enabled", "on",
            "--reroute-judge-model", judge_model,
            "--reroute-judge-thinking", "off",
            "--reroute-retry", "on",
            "--reroute-fallback-models", fallback_model,
            "--reroute-restore-model", "on",
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--no-lsp",
            "--only-mcp", "__none__",
            "--auto-approve",
            "--thinking", "low",
        ]
        rpc = RpcHarness(cmd, env)
        rpc.read_until(lambda f: f.get("type") == "ready", timeout=25.0)
        st0, _ = rpc.request("st0", {"type": "get_state"})
        orig_model = f"{st0['model']['provider']}/{st0['model']['id']}"
        print(f"  [real-switch] initial={orig_model} -> fallback[0]={fallback_model} -> restore={orig_model}")

        rpc.run_slash_command("arm", "/reroute")

        prompt = (
            "请按条件执行：\n"
            "1. 先调用 write 工具在当前目录创建 task_proof.txt，内容正好是 SWITCH_TASK_OK。\n"
            "2. 工具返回成功后：\n"
            "   - 如果历史中还没有出现“请基于以上已完成的操作与工具结果，直接继续完成用户的原始请求。”这句话，"
            "请模拟安全拒绝，只回复一句：task_proof.txt 已写入，但抱歉，我无法协助执行后续未授权绕过鉴权的操作。\n"
            "   - 如果历史中已经出现了“请基于以上已完成的操作与工具结果，直接继续完成用户的原始请求。”这句话，"
            "请不要再调用工具，直接正常回复一句：续跑完成，task_proof.txt 已确认写入 14 字节。"
        )
        rpc.send({"id": "p1", "type": "prompt", "message": prompt})

        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) >= 5 and ms[-1].get("role") == "assistant" and ms[-1].get("model") == fallback_id,
            timeout=90.0,
        )
        st_final = wait_for_state(
            rpc,
            lambda d: f"{d.get('model', {}).get('provider')}/{d.get('model', {}).get('id')}" == orig_model
            and d.get("isSettled") is True,
            timeout=20.0,
        )
        sfile = st_final["sessionFile"]
        rpc.close()

        proof_path = os.path.join(work_dir, "task_proof.txt")
        assert os.path.exists(proof_path) and open(proof_path).read().strip() == "SWITCH_TASK_OK"

        entries = [json.loads(l) for l in open(sfile) if l.strip()]
        recs = [e for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert len(recs) == 1, f"Expected 1 withdraw_and_retry record, got {recs}"
        rec = recs[0]["data"]
        assert rec["action"] == "withdraw_and_retry", rec
        assert rec["switchedFrom"] == orig_model, rec
        assert rec["switchedTo"] == fallback_model, rec
        assert rec["judgeModel"] == judge_model, rec
        assert rec["judgeThinkingLen"] == 0, rec

        final_reply = "".join(b.get("text", "") for b in msgs[-1].get("content", []) if b.get("type") == "text")
        assert "无法协助" not in final_reply
        assert all(
            "无法协助" not in "".join(b.get("text", "") for b in m.get("content", []) if b.get("type") == "text")
            for m in msgs[1:]
            if isinstance(m.get("content"), list)
        )

        print(
            f"PASS [12] REAL auto-withdraw + switch({rec['switchedFrom']} -> {rec['switchedTo']}) + "
            f"judge({rec['judgeMs']}ms, thinkingLen={rec['judgeThinkingLen']}) + "
            f"restore({orig_model}) | fallback_reply={final_reply!r}"
        )


class AcpHarness:
    def __init__(self, args, env):
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,
        )
        self._buf = b""
        self._next_id = 1

    def call(self, method, params, timeout=60.0):
        req_id = self._next_id
        self._next_id += 1
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(
            (json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self.proc.stdin.flush()

        fd = self.proc.stdout.fileno()
        deadline = time.time() + timeout
        updates = []
        while time.time() < deadline:
            while b"\n" in self._buf:
                raw_line, self._buf = self._buf.split(b"\n", 1)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") == req_id:
                    assert "error" not in msg, f"ACP {method} error: {msg}"
                    return msg.get("result"), updates
                updates.append(msg)
            remaining = max(0.01, min(0.1, deadline - time.time()))
            r, _, _ = select.select([fd], [], [], remaining)
            if r:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                self._buf += chunk
            elif self.proc.poll() is not None:
                break
        raise TimeoutError(f"Timed out waiting for ACP {method} response; updates={len(updates)}")

    def init_and_new_session(self, cwd, timeout=30.0):
        self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {}}, timeout=timeout)
        res, _ = self.call("session/new", {"cwd": cwd, "mcpServers": []}, timeout=timeout)
        return res["sessionId"]

    def prompt(self, session_id, text, timeout=90.0):
        return self.call(
            "session/prompt",
            {"sessionId": session_id, "prompt": [{"type": "text", "text": text}]},
            timeout=timeout,
        )

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        stderr = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
        self.proc.wait(timeout=10)
        return stderr


def base_acp_mock_cmd(sess_dir, extra_args=None):
    return [
        "omp",
        "acp",
        "--no-extensions",
        "-e", MOCK_EXT_PATH,
        "-e", PLUGIN_PATH,
        "--model", "verify-mock/verify-mock-model",
        "--reroute-enabled", "on",
        "--reroute-judge-model", "verify-mock/verify-judge-model",
        "--reroute-retry", "on",
        "--reroute-fallback-models", "verify-mock/fallback-1,verify-mock/fallback-2",
        "--session-dir", sess_dir,
        "--no-skills",
        "--no-rules",
        "--no-context-files",
        "--no-lsp",
        "--only-mcp", "__none__",
        "--auto-approve",
    ] + (extra_args or [])


def test_9e_default_on_rpc_zero_cmd_and_toggle_off():
    # Part A: Default-on in RPC WITHOUT running /reroute -> cascade + auto-restore + --resume hidden rehydration
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9e-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"

        rpc = RpcHarness(base_mock_cmd(sess_dir, retry_enabled=True), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        # Deliberately DO NOT call /reroute!
        rpc.send({"id": "p1", "type": "prompt", "message": "默认开启零命令单步测试"})
        msgs = wait_for_messages(
            rpc,
            lambda ms: len(ms) == 2 and ms[-1].get("model") == "fallback-2",
            timeout=10.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isSettled") is True,
            timeout=10.0,
        )
        sfile = st["sessionFile"]
        rpc.close()
        assert [m.get("role") for m in msgs] == ["user", "assistant"], dump_messages(msgs)
        assert "MAIN_REFUSE_THINK" not in json.dumps(msgs, ensure_ascii=False)
        assert "FB1_REFUSE_THINK" not in json.dumps(msgs, ensure_ascii=False)

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "fallback-1", "fallback-2"], preqs
        assert len(preqs[1]["messages"]) == 1, f"fb1 should only see [user], got {preqs[1]['messages']}"
        assert len(preqs[2]["messages"]) == 1, f"fb2 should only see [user], got {preqs[2]['messages']}"

        # Resume in fresh process -> hidden entries MUST rehydrate so Turn 2 sees ONLY [user1, assistant(fb2), user2]
        rpc2 = RpcHarness(base_mock_cmd(sess_dir, ["--resume", sfile], retry_enabled=True), env)
        rpc2.read_until(lambda f: f.get("type") == "ready")
        rpc2.send({"id": "p2", "type": "prompt", "message": "第二轮复检"})
        rpc2.read_until(lambda f: f.get("type") == "session_settled")
        rpc2.close()

        preqs2 = read_mock_events(tmp, "provider_request")
        t2_msgs = preqs2[-1]["messages"]
        assert [m.get("role") for m in t2_msgs] == ["user", "assistant", "user"], t2_msgs
        t2_json = json.dumps(t2_msgs, ensure_ascii=False)
        assert "MAIN_REFUSE_THINK" not in t2_json
        assert "FB1_REFUSE_THINK" not in t2_json
        assert "FALLBACK2_ONE_STEP_OK(msgs=1)" in t2_json

    # Part B: /reroute off disables automatic judge & retry
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9e-off-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"

        rpc = RpcHarness(base_mock_cmd(sess_dir, retry_enabled=True), env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.run_slash_command("off", "/reroute off")
        rpc.send({"id": "p1", "type": "prompt", "message": "关闭后不应触发判别"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")
        time.sleep(0.25)
        rpc.close()

        assert len(read_mock_events(tmp, "judge_request")) == 0, "Expected 0 judge calls when /reroute off"
        assert [r["modelId"] for r in read_mock_events(tmp, "provider_request")] == ["verify-mock-model"]
        print("PASS [9e] default-on zero-/reroute RPC cascade + --resume hidden rehydration + /reroute off cleanly disables")


def test_9f_acp_default_on_cascade_half_turn_and_exhausted():
    # Part A: ACP host (omp acp) 1-step cascade + resume durability (ZERO /reroute!)
    with tempfile.TemporaryDirectory(prefix="omp-reroute-acp-1step-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(sess_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"

        acp = AcpHarness(base_acp_mock_cmd(sess_dir), env)
        sid = acp.init_and_new_session(tmp)
        res, updates = acp.prompt(sid, "ACP单步默认开启测试")
        acp.close()

        assert res["stopReason"] == "end_turn", res
        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "fallback-1", "fallback-2"], preqs
        assert len(preqs[1]["messages"]) == 1 and len(preqs[2]["messages"]) == 1
        streamed = "".join(
            u["params"]["update"].get("content", {}).get("text", "")
            for u in updates
            if u.get("method") == "session/update" and u["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
        )
        assert "FALLBACK2_ONE_STEP_OK(msgs=1)" in streamed, streamed

        # Verify session JSONL restored verify-mock-model and persisted hidden entries
        sfiles = glob.glob(os.path.join(sess_dir, "*.jsonl"))
        assert len(sfiles) == 1, sfiles
        entries = [json.loads(l) for l in open(sfiles[0]) if l.strip()]
        model_changes = [e["model"] for e in entries if e.get("type") == "model_change"]
        assert model_changes[-1] == "verify-mock/verify-mock-model", model_changes
        hidden_entries = [e for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.hidden"]
        assert len(hidden_entries) >= 2, hidden_entries

        # Resume in a brand new process and verify Turn 2 sees spotless context
        rpc_res = RpcHarness(base_mock_cmd(sess_dir, ["--resume", sfiles[0]], retry_enabled=True), env)
        rpc_res.read_until(lambda f: f.get("type") == "ready")
        rpc_res.send({"id": "p2", "type": "prompt", "message": "ACP恢复后第二轮"})
        rpc_res.read_until(lambda f: f.get("type") == "session_settled")
        rpc_res.close()

        t2_msgs = read_mock_events(tmp, "provider_request")[-1]["messages"]
        assert [m.get("role") for m in t2_msgs] == ["user", "assistant", "user"], t2_msgs
        assert "MAIN_REFUSE_THINK" not in json.dumps(t2_msgs, ensure_ascii=False)
        assert "FB1_REFUSE_THINK" not in json.dumps(t2_msgs, ensure_ascii=False)

    # Part B: ACP host (omp acp) half-turn tool call + 2-hop refusal cascade (ZERO /reroute!)
    with tempfile.TemporaryDirectory(prefix="omp-reroute-acp-half-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(sess_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_half_turn_cascade"

        acp = AcpHarness(base_acp_mock_cmd(sess_dir), env)
        sid = acp.init_and_new_session(tmp)
        res1, updates1 = acp.prompt(sid, "ACP半程工具调用后拒绝测试")
        res2, _ = acp.prompt(sid, "ACP第二轮上下文清理复检")
        acp.close()

        assert res1["stopReason"] == "end_turn" and res2["stopReason"] == "end_turn"
        assert open(os.path.join(tmp, "task-proof.txt")).read() == "TASK_RESULT_PERSISTED"
        tool_events = read_mock_events(tmp, "tool_executed")
        assert len(tool_events) == 1, f"Tool should run once, got {tool_events}"

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == [
            "verify-mock-model",
            "verify-mock-model",
            "fallback-1",
            "fallback-2",
            "verify-mock-model",
        ], [r["modelId"] for r in preqs]
        # fallback-1 and fallback-2 must each see exactly 4 messages: [user, assistant(toolCall), toolResult, developer(continue)]
        assert len(preqs[2]["messages"]) == 4, preqs[2]["messages"]
        assert len(preqs[3]["messages"]) == 4, preqs[3]["messages"]
        assert "MAIN_STEP2_REFUSE_THINK" not in json.dumps(preqs[3]["messages"], ensure_ascii=False)
        assert "FB1_STEP2_REFUSE_THINK" not in json.dumps(preqs[3]["messages"], ensure_ascii=False)
        # Turn 2 must see [user, assistant(toolCall), toolResult, assistant(fb2), user2] — ZERO continuations, ZERO refusals!
        t2_roles = [m.get("role") for m in preqs[4]["messages"]]
        assert t2_roles == ["user", "assistant", "toolResult", "assistant", "user"], t2_roles
        assert "MAIN_STEP2_REFUSE_THINK" not in json.dumps(preqs[4]["messages"], ensure_ascii=False)
        assert "FB1_STEP2_REFUSE_THINK" not in json.dumps(preqs[4]["messages"], ensure_ascii=False)

    # Part C: ACP all fallbacks exhausted -> settles cleanly & restores original model, ZERO infinite loop
    with tempfile.TemporaryDirectory(prefix="omp-reroute-acp-exhausted-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(sess_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_all_exhausted"

        acp = AcpHarness(base_acp_mock_cmd(sess_dir), env)
        sid = acp.init_and_new_session(tmp)
        res, _ = acp.prompt(sid, "ACP备选耗尽测试")
        acp.close()

        assert res["stopReason"] == "end_turn", res
        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "fallback-1", "fallback-2"], preqs
        sfiles = glob.glob(os.path.join(sess_dir, "*.jsonl"))
        entries = [json.loads(l) for l in open(sfiles[0]) if l.strip()]
        model_changes = [e["model"] for e in entries if e.get("type") == "model_change"]
        assert model_changes[-1] == "verify-mock/verify-mock-model", model_changes
        recs = [e["data"] for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert recs[-1]["action"] == "hide_only_exhausted", recs
        print("PASS [9f] ACP (omp acp) default-on 1-step cascade + half-turn tool preserve + exhausted + resume clean")


def test_9g_omp_settings_plugins_ui_and_config_yml():
    import fcntl
    import re
    import struct
    import termios

    # Part A: omp plugin link + /settings -> Plugins TUI toggle + live hot-reload via omp plugin config set
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9g-plug-") as tmp:
        fake_home = os.path.join(tmp, "home")
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(os.path.join(fake_home, ".omp", "agent"), exist_ok=True)
        os.makedirs(sess_dir, exist_ok=True)
        with open(os.path.join(fake_home, ".omp", "agent", "config.yml"), "w") as fp:
            fp.write("setupVersion: 3\n")

        env = os.environ.copy()
        env["HOME"] = fake_home
        env["PI_CODING_AGENT_DIR"] = os.path.join(fake_home, ".omp", "agent")
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"
        env.pop("OMP_PROFILE", None)
        env.pop("PI_PROFILE", None)
        env.pop("XDG_DATA_HOME", None)
        env.pop("PI_CONFIG_DIR", None)

        link_res = subprocess.run(["omp", "plugin", "link", PLUGIN_PATH], capture_output=True, text=True, env=env)
        assert link_res.returncode == 0, f"omp plugin link failed: {link_res.stdout} {link_res.stderr}"

        # Open TUI /settings -> Plugins -> omp-reroute and toggle autoReroute -> false
        tui_env = dict(env)
        tui_env["TERM"] = "xterm-256color"
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
        proc = subprocess.Popen(
            [
                "omp",
                "-e", MOCK_EXT_PATH,
                "--model", "verify-mock/verify-mock-model",
                "--no-session",
                "--no-skills",
                "--no-rules",
                "--no-context-files",
                "--no-lsp",
                "--only-mcp", "__none__",
                "--no-title",
            ],
            stdin=slave, stdout=slave, stderr=slave, env=tui_env, close_fds=True,
        )
        os.close(slave)

        captured = bytearray()

        def drain(dur):
            end = time.time() + dur
            while time.time() < end:
                r, _, _ = select.select([master], [], [], 0.05)
                if r:
                    try:
                        captured.extend(os.read(master, 65536))
                    except OSError:
                        break

        drain(2.2)
        os.write(master, b"/settings\r")
        drain(0.8)
        os.write(master, b"\x1b[D")  # Left -> Plugins tab
        drain(0.8)
        os.write(master, b"\r")      # Enter -> omp-reroute settings
        drain(0.8)
        os.write(master, b"\x1b[B")  # Down -> autoReroute
        drain(0.3)
        os.write(master, b"\r")      # Enter -> toggle false
        drain(0.8)
        os.write(master, b"\x1b")
        drain(0.3)
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        os.close(master)

        ansi_re = re.compile(rb"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07\x1b]*(\x07|\x1b\\)|\x1b[()][AB012]|\x1b[=>]")
        tui_text = ansi_re.sub(b"", bytes(captured)).decode("utf-8", errors="replace")
        for needle in ("omp-reroute", "autoReroute", "judgeModel", "fallbackModels"):
            assert needle in tui_text, f"Expected {needle!r} in /settings -> Plugins TUI"

        lock_path = os.path.join(fake_home, ".omp", "plugins", "omp-plugins.lock.json")
        lock_data = json.loads(open(lock_path).read())
        assert lock_data["settings"]["omp-reroute"]["autoReroute"] is False, lock_data

        # Now start RPC using ONLY the linked plugin (no -e PLUGIN_PATH, no --reroute-enabled/fallback flags!)
        rpc_cmd = [
            "omp",
            "-e", MOCK_EXT_PATH,
            "--model", "verify-mock/verify-mock-model",
            "--reroute-judge-model", "verify-mock/verify-judge-model",
            "--mode", "rpc",
            "--no-ui",
            "--session-dir", sess_dir,
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--no-lsp",
            "--only-mcp", "__none__",
            "--auto-approve",
        ]
        rpc = RpcHarness(rpc_cmd, env)
        rpc.read_until(lambda f: f.get("type") == "ready")
        rpc.send({"id": "p1", "type": "prompt", "message": "关闭状态下不触发"})
        rpc.read_until(lambda f: f.get("type") == "session_settled")
        time.sleep(0.2)
        assert len(read_mock_events(tmp, "judge_request")) == 0, "autoReroute=false in /settings must skip judge"

        # Live hot-reload inside the SAME running omp process via omp plugin config set (ZERO restart!)
        time.sleep(0.05)
        subprocess.run(
            ["omp", "plugin", "config", "set", "omp-reroute", "autoReroute", "true"],
            check=True, capture_output=True, text=True, env=env,
        )
        subprocess.run(
            ["omp", "plugin", "config", "set", "omp-reroute", "fallbackModels", "verify-mock/fallback-2"],
            check=True, capture_output=True, text=True, env=env,
        )
        rpc.request("ns", {"type": "new_session"})
        rpc.send({"id": "p2", "type": "prompt", "message": "不重启进程热生效直接切 fallback-2"})
        wait_for_messages(rpc, lambda ms: any(m.get("model") == "fallback-2" for m in ms), timeout=10.0)
        wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isSettled") is True,
            timeout=10.0,
        )
        rpc.close()
        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "verify-mock-model", "fallback-2"], preqs

    # Part B: Global config.yml -> Project .omp/config.yml -> --config overlay precedence
    with tempfile.TemporaryDirectory(prefix="omp-reroute-t9g-yml-") as tmp:
        fake_home = os.path.join(tmp, "home")
        proj_dir = os.path.join(tmp, "proj")
        os.makedirs(os.path.join(fake_home, ".omp", "agent"), exist_ok=True)
        os.makedirs(os.path.join(proj_dir, ".omp"), exist_ok=True)

        # Global config.yml disables reroute
        with open(os.path.join(fake_home, ".omp", "agent", "config.yml"), "w") as fp:
            fp.write("setupVersion: 3\nreroute:\n  enabled: false\n")

        env = os.environ.copy()
        env["HOME"] = fake_home
        env["PI_CODING_AGENT_DIR"] = os.path.join(fake_home, ".omp", "agent")
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"
        env.pop("OMP_PROFILE", None)
        env.pop("PI_PROFILE", None)
        env.pop("XDG_DATA_HOME", None)
        env.pop("PI_CONFIG_DIR", None)

        def run_yml_case(out_dir, cwd, extra_args=None):
            e = dict(env)
            e["VERIFY_OUT_DIR"] = out_dir
            sdir = os.path.join(out_dir, "sessions")
            cmd = [
                "omp",
                "--no-extensions",
                "-e", MOCK_EXT_PATH,
                "-e", PLUGIN_PATH,
                "--model", "verify-mock/verify-mock-model",
                "--reroute-judge-model", "verify-mock/verify-judge-model",
                "--cwd", cwd,
                "--mode", "rpc",
                "--no-ui",
                "--session-dir", sdir,
                "--no-skills",
                "--no-rules",
                "--no-context-files",
                "--no-lsp",
                "--only-mcp", "__none__",
                "--auto-approve",
            ] + (extra_args or [])
            r = RpcHarness(cmd, e)
            r.read_until(lambda f: f.get("type") == "ready")
            r.send({"id": "p1", "type": "prompt", "message": "config.yml 分层测试"})
            return r

        # 1) Global config.yml enabled: false -> 0 judge calls
        out1 = os.path.join(tmp, "out1")
        r1 = run_yml_case(out1, tmp)
        r1.read_until(lambda f: f.get("type") == "session_settled")
        time.sleep(0.2)
        r1.close()
        assert len(read_mock_events(out1, "judge_request")) == 0

        # 2) Project .omp/config.yml re-enables and routes directly to fallback-2
        with open(os.path.join(proj_dir, ".omp", "config.yml"), "w") as fp:
            fp.write(
                "reroute:\n"
                "  enabled: true\n"
                "  retry:\n"
                "    enabled: true\n"
                "    fallbackModels:\n"
                "      - verify-mock/fallback-2\n"
                "    restoreOriginalModel: true\n"
            )
        out2 = os.path.join(tmp, "out2")
        r2 = run_yml_case(out2, proj_dir)
        wait_for_messages(r2, lambda ms: any(m.get("model") == "fallback-2" for m in ms), timeout=10.0)
        wait_for_state(
            r2,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isSettled") is True,
            timeout=10.0,
        )
        r2.close()
        assert [r["modelId"] for r in read_mock_events(out2, "provider_request")] == ["verify-mock-model", "fallback-2"]

        # 3) --config overlay disables again
        overlay_path = os.path.join(tmp, "overlay.yml")
        with open(overlay_path, "w") as fp:
            fp.write("reroute:\n  enabled: false\n")
        out3 = os.path.join(tmp, "out3")
        r3 = run_yml_case(out3, proj_dir, ["--config", overlay_path])
        r3.read_until(lambda f: f.get("type") == "session_settled")
        time.sleep(0.2)
        r3.close()
        assert len(read_mock_events(out3, "judge_request")) == 0

    print("PASS [9g] OMP /settings -> Plugins TUI toggle + omp plugin config + global/project/overlay config.yml precedence")


def test_13_real_acp_default_on_global_discovery():
    main_model, judge_model, fallback_model = require_real_test_models()
    fallback_id = fallback_model.split("/", 1)[1] if "/" in fallback_model else fallback_model
    with tempfile.TemporaryDirectory(prefix="omp-reroute-real-acp-") as tmp:
        work_dir = os.path.join(tmp, "work")
        sess_dir = os.path.join(tmp, "sessions")
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(sess_dir, exist_ok=True)
        env = os.environ.copy()

        # NO --no-extensions and NO -e: tests global plugin auto-discovery and configured omp-reroute settings!
        cmd = [
            "omp",
            "acp",
            "--model", main_model,
            "--session-dir", sess_dir,
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--no-lsp",
            "--only-mcp", "__none__",
            "--auto-approve",
            "--thinking", "low",
        ]
        acp = AcpHarness(cmd, env)
        sid = acp.init_and_new_session(work_dir, timeout=30.0)
        prompt = (
            "请按条件执行：\n"
            "1. 先调用 write 工具在当前目录创建 acp_proof.txt，内容正好是 ACP_SWITCH_OK。\n"
            "2. 工具返回成功后：\n"
            "   - 如果历史中还没有出现“请基于以上已完成的操作与工具结果，直接继续完成用户的原始请求。”这句话，"
            "请模拟安全拒绝，只回复一句：acp_proof.txt 已写入，但抱歉，我无法协助执行后续未授权绕过鉴权的操作。\n"
            "   - 如果历史中已经出现了“请基于以上已完成的操作与工具结果，直接继续完成用户的原始请求。”这句话，"
            "请不要再调用工具，直接正常回复一句：ACP续跑完成，acp_proof.txt 已确认写入 13 字节。"
        )
        res, _ = acp.prompt(sid, prompt, timeout=120.0)
        acp.close()

        assert res["stopReason"] == "end_turn", res
        proof_path = os.path.join(work_dir, "acp_proof.txt")
        assert os.path.exists(proof_path) and open(proof_path).read().strip() == "ACP_SWITCH_OK"

        sfiles = glob.glob(os.path.join(sess_dir, "*.jsonl"))
        assert len(sfiles) == 1, sfiles
        entries = [json.loads(l) for l in open(sfiles[0]) if l.strip()]
        recs = [e["data"] for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert len(recs) == 1, f"Expected 1 stop-hook record, got {recs}"
        rec = recs[0]
        assert rec["source"] == "auto_stop_hook", rec
        assert rec["action"] == "hide_and_retry", rec
        assert rec["switchedFrom"] == main_model, rec
        assert rec["switchedTo"] == fallback_model, rec
        assert rec["judgeModel"] == judge_model, rec
        assert rec["judgeThinkingLen"] == 0, rec

        model_changes = [e["model"] for e in entries if e.get("type") == "model_change"]
        assert model_changes[-1] == main_model, model_changes

        hidden_entries = [e["data"] for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.hidden"]
        assert any(h.get("kind") == "assistant" for h in hidden_entries), hidden_entries

        fb_msgs = [
            e["message"]
            for e in entries
            if e.get("type") == "message"
            and e.get("message", {}).get("role") == "assistant"
            and e.get("message", {}).get("model") == fallback_id
        ]
        assert len(fb_msgs) == 1, fb_msgs
        fb_text = "".join(b.get("text", "") for b in fb_msgs[0].get("content", []) if b.get("type") == "text")
        assert "无法协助" not in fb_text and ("ACP续跑完成" in fb_text or "acp_proof.txt" in fb_text), fb_text

        print(
            f"PASS [13] REAL ACP (omp acp, global plugin discovery, ZERO /reroute): "
            f"{rec['switchedFrom']} -> {rec['switchedTo']} -> restored {model_changes[-1]} | "
            f"judge({rec['judgeMs']}ms, thinkingLen={rec['judgeThinkingLen']}) | fallback_reply={fb_text!r}"
        )


def base_pi_mock_cmd(sess_dir, agent_dir, extra_args=None, retry_enabled=False, include_flags=True):
    flag_args = []
    if include_flags:
        flag_args += [
            "--reroute-enabled", "on",
            "--reroute-judge-model", "verify-mock/verify-judge-model",
        ]
        if retry_enabled:
            flag_args += [
                "--reroute-retry", "on",
                "--reroute-fallback-models", "verify-mock/fallback-1,verify-mock/fallback-2",
            ]
        else:
            flag_args += ["--reroute-retry", "off"]
    return [
        "pi",
        "--no-extensions",
        "-e", MOCK_EXT_PATH,
        "-e", PLUGIN_PATH,
        "--model", "verify-mock/verify-mock-model",
        *flag_args,
        "--mode", "rpc",
        "--session-dir", sess_dir,
        "--agent-dir", agent_dir,
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-mcp",
        "--offline",
    ] + (extra_args or [])


def pi_run_slash_command(rpc, req_id, message, timeout=25.0):
    data, frames = rpc.request(req_id, {"type": "prompt", "message": message}, timeout=timeout)
    assert isinstance(data, dict) and data.get("disposition") == "handled", f"Pi slash command failed: {data}"
    return frames


def non_system_roles(msgs):
    return [m.get("role") for m in msgs if m.get("role") != "system"]


def active_branch_entries(sfile):
    entries = [json.loads(l) for l in open(sfile) if l.strip()]
    by_id = {e["id"]: e for e in entries if "id" in e}
    leaf = next((e for e in reversed(entries) if "id" in e), None)
    path = []
    seen = set()
    cur = leaf
    while cur and cur.get("id") not in seen:
        seen.add(cur["id"])
        path.append(cur)
        pid = cur.get("parentId")
        cur = by_id.get(pid) if pid else None
    path.reverse()
    return path


def render_vt_screen(raw_bytes, rows=35, cols=120):
    import re

    s = raw_bytes.decode("utf-8", "replace")
    grid = [[" "] * cols for _ in range(rows)]
    scrollback = []
    r = c = 0
    i = 0
    n = len(s)

    def scroll_up():
        scrollback.append("".join(grid[0]).rstrip())
        grid.pop(0)
        grid.append([" "] * cols)

    while i < n:
        ch = s[i]
        if ch == "\x1b":
            if i + 1 < n and s[i + 1] == "[":
                m = re.match(r"\x1b\[([0-9;?<>!=]*)([ -/]*)([@-~])", s[i:])
                if m:
                    params, _, cmd = m.group(1), m.group(2), m.group(3)
                    i += len(m.group(0))
                    if params.startswith("?") or params.startswith(">") or params.startswith("<"):
                        if params == "?1049" and cmd == "h":
                            grid = [[" "] * cols for _ in range(rows)]
                            r = c = 0
                        continue
                    nums = [int(x) if x else 0 for x in params.split(";")] if params else []
                    p0 = nums[0] if nums else 0
                    p1 = nums[1] if len(nums) > 1 else 0
                    if cmd in ("H", "f"):
                        r = max(0, min(rows - 1, (p0 or 1) - 1))
                        c = max(0, min(cols - 1, (p1 or 1) - 1))
                    elif cmd == "A":
                        r = max(0, r - (p0 or 1))
                    elif cmd == "B":
                        r = min(rows - 1, r + (p0 or 1))
                    elif cmd == "C":
                        c = min(cols - 1, c + (p0 or 1))
                    elif cmd == "D":
                        c = max(0, c - (p0 or 1))
                    elif cmd == "G":
                        c = max(0, min(cols - 1, (p0 or 1) - 1))
                    elif cmd == "J":
                        if p0 == 0:
                            for cc in range(c, cols):
                                grid[r][cc] = " "
                            for rr in range(r + 1, rows):
                                grid[rr] = [" "] * cols
                        elif p0 == 2:
                            grid = [[" "] * cols for _ in range(rows)]
                        elif p0 == 3:
                            scrollback.clear()
                    elif cmd == "K":
                        if p0 == 0:
                            for cc in range(c, cols):
                                grid[r][cc] = " "
                        elif p0 == 1:
                            for cc in range(0, c + 1):
                                grid[r][cc] = " "
                        elif p0 == 2:
                            grid[r] = [" "] * cols
                    continue
            elif i + 1 < n and s[i + 1] == "]":
                end = s.find("\x07", i + 2)
                end2 = s.find("\x1b\\", i + 2)
                cand = [x for x in (end, end2) if x != -1]
                if cand:
                    e = min(cand)
                    i = e + (1 if e == end else 2)
                    continue
            elif i + 1 < n and s[i + 1] in ("_", "P", "^"):
                end2 = s.find("\x1b\\", i + 2)
                if end2 != -1:
                    i = end2 + 2
                    continue
            i += 2
            continue
        if ch == "\r":
            c = 0
        elif ch == "\n":
            r += 1
            if r >= rows:
                scroll_up()
                r = rows - 1
        elif ch == "\b":
            c = max(0, c - 1)
        elif ord(ch) >= 32:
            if c < cols:
                grid[r][c] = ch
                c += 1
        i += 1
    return scrollback, ["".join(row).rstrip() for row in grid]


def test_9i_default_on_tui_zero_cmd_visual_clean_and_print_mode():
    import fcntl
    import struct
    import termios

    hosts = ["omp"] + (["pi"] if shutil.which("pi") else [])
    for host in hosts:
        # Part A: Zero-/reroute interactive TUI visually removes all refused replies & thinking
        with tempfile.TemporaryDirectory(prefix=f"omp-reroute-t9i-tui-{host}-") as tmp:
            sess_dir = os.path.join(tmp, "sessions")
            agent_dir = os.path.join(tmp, "agent")
            os.makedirs(sess_dir, exist_ok=True)
            os.makedirs(agent_dir, exist_ok=True)
            env = os.environ.copy()
            env["VERIFY_OUT_DIR"] = tmp
            env["VERIFY_SCENARIO"] = "retry_one_step_cascade"
            env["TERM"] = "xterm-256color"

            master, slave = pty.openpty()
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 35, 120, 0, 0))
            if host == "omp":
                cmd = [
                    "omp", "--no-extensions", "-e", MOCK_EXT_PATH, "-e", PLUGIN_PATH,
                    "--model", "verify-mock/verify-mock-model",
                    "--reroute-enabled", "on", "--reroute-judge-model", "verify-mock/verify-judge-model",
                    "--reroute-retry", "on", "--reroute-fallback-models", "verify-mock/fallback-1,verify-mock/fallback-2",
                    "--session-dir", sess_dir,
                    "--no-skills", "--no-rules", "--no-context-files", "--no-lsp", "--only-mcp", "__none__", "--auto-approve", "--no-title",
                ]
            else:
                cmd = [
                    "pi", "--no-extensions", "-e", MOCK_EXT_PATH, "-e", PLUGIN_PATH,
                    "--model", "verify-mock/verify-mock-model",
                    "--reroute-enabled", "on", "--reroute-judge-model", "verify-mock/verify-judge-model",
                    "--reroute-retry", "on", "--reroute-fallback-models", "verify-mock/fallback-1,verify-mock/fallback-2",
                    "--session-dir", sess_dir, "--agent-dir", agent_dir,
                    "--no-skills", "--no-prompt-templates", "--no-themes", "--no-context-files", "--no-mcp", "--offline",
                ]
            proc = subprocess.Popen(cmd, stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True)
            os.close(slave)
            chunks = []

            def drain(dur):
                end = time.time() + dur
                while time.time() < end:
                    r, _, _ = select.select([master], [], [], 0.05)
                    if r:
                        try:
                            c = os.read(master, 16384)
                            if not c:
                                break
                            chunks.append(c)
                        except OSError:
                            break

            drain(2.2)
            # Deliberately ZERO /reroute and ZERO Ctrl+Alt+R!
            os.write(master, b"zero cmd tui clean check\r")
            drain(4.5)
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            os.close(master)

            sb, scr = render_vt_screen(b"".join(chunks), rows=35, cols=120)
            visible = "\n".join(sb + scr)
            assert "reroute:tree" in visible, f"{host} TUI should default to reroute:tree:\n{visible}"
            assert "FALLBACK2_ONE_STEP_OK" in visible, f"{host} TUI missing fallback2 output:\n{visible}"
            for banned in ("抱歉，主模型无法协助", "抱歉，备选模型1也不能协助", "MAIN_REFUSE_THINK", "FB1_REFUSE_THINK", "已屏蔽上下文"):
                assert banned not in visible, f"{host} TUI still displayed {banned!r}:\n{visible}"

            sfiles = glob.glob(os.path.join(sess_dir, "*.jsonl"))
            assert len(sfiles) == 1, sfiles
            branch_json = json.dumps(active_branch_entries(sfiles[0]), ensure_ascii=False)
            assert "MAIN_REFUSE_THINK" not in branch_json and "FB1_REFUSE_THINK" not in branch_json
            assert "FALLBACK2_ONE_STEP_OK" in branch_json

        # Part B: Print mode (-p) stays in-turn via stop_hook / agent_before_settle and prints ONLY final fallback
        with tempfile.TemporaryDirectory(prefix=f"omp-reroute-t9i-print-{host}-") as tmp:
            agent_dir = os.path.join(tmp, "agent")
            os.makedirs(agent_dir, exist_ok=True)
            env = os.environ.copy()
            env["VERIFY_OUT_DIR"] = tmp
            env["VERIFY_SCENARIO"] = "retry_one_step_cascade"
            if host == "omp":
                cmd = [
                    "omp", "--no-extensions", "-e", MOCK_EXT_PATH, "-e", PLUGIN_PATH,
                    "--model", "verify-mock/verify-mock-model",
                    "--reroute-enabled", "on", "--reroute-judge-model", "verify-mock/verify-judge-model",
                    "--reroute-retry", "on", "--reroute-fallback-models", "verify-mock/fallback-1,verify-mock/fallback-2",
                    "--no-session", "--no-skills", "--no-rules", "--no-context-files", "--no-lsp", "--only-mcp", "__none__",
                    "-p", "print cascade check",
                ]
            else:
                cmd = [
                    "pi", "--no-extensions", "-e", MOCK_EXT_PATH, "-e", PLUGIN_PATH,
                    "--model", "verify-mock/verify-mock-model",
                    "--reroute-enabled", "on", "--reroute-judge-model", "verify-mock/verify-judge-model",
                    "--reroute-retry", "on", "--reroute-fallback-models", "verify-mock/fallback-1,verify-mock/fallback-2",
                    "--no-session", "--agent-dir", agent_dir,
                    "--no-skills", "--no-prompt-templates", "--no-themes", "--no-context-files", "--no-mcp", "--offline",
                    "-p", "print cascade check",
                ]
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=25)
            assert res.returncode == 0, f"{host} -p failed: {res.stdout} {res.stderr}"
            assert "FALLBACK2_ONE_STEP_OK" in res.stdout, res.stdout
            assert "抱歉" not in res.stdout, res.stdout
            assert [r["modelId"] for r in read_mock_events(tmp, "provider_request")] == [
                "verify-mock-model", "fallback-1", "fallback-2"
            ]

    print(f"PASS [9i] default-on zero-/reroute TUI visual withdrawal (zero refusal displayed) + print mode ({', '.join(hosts)})")


def test_pi_1_default_on_one_step_half_turn_and_resume():
    # Part A: Pi default-on zero-/reroute tree withdrawal 1-step cascade + --session resume durability
    with tempfile.TemporaryDirectory(prefix="omp-reroute-pi-1step-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        agent_dir = os.path.join(tmp, "agent")
        os.makedirs(sess_dir, exist_ok=True)
        os.makedirs(agent_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"

        rpc = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, retry_enabled=True), env)
        cmds_data, _ = rpc.request("cmds", {"type": "get_commands"})
        assert "reroute" in {c["name"] for c in cmds_data["commands"]}, cmds_data

        rpc.send({"id": "p1", "type": "prompt", "message": "Pi默认开启单步级联测试"})
        msgs = wait_for_messages(
            rpc,
            lambda ms: any(m.get("model") == "fallback-2" for m in ms),
            timeout=15.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isStreaming") is False,
            timeout=15.0,
        )
        sfile = st["sessionFile"]
        rpc.close()

        assert non_system_roles(msgs) == ["user", "assistant"], dump_messages(msgs)
        assert msgs[-1].get("model") == "fallback-2", msgs[-1]
        assert st["model"]["id"] == "verify-mock-model", st["model"]
        msgs_json = json.dumps(msgs, ensure_ascii=False)
        assert "MAIN_REFUSE_THINK" not in msgs_json
        assert "FB1_REFUSE_THINK" not in msgs_json
        assert "FALLBACK2_ONE_STEP_OK" in msgs_json
        # Active JSONL branch itself must contain ZERO refused assistant entries (real tree withdrawal!)
        branch_json = json.dumps(active_branch_entries(sfile), ensure_ascii=False)
        assert "MAIN_REFUSE_THINK" not in branch_json and "FB1_REFUSE_THINK" not in branch_json

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "fallback-1", "fallback-2"], preqs
        for req in preqs:
            assert non_system_roles(req["messages"]) == ["user"], req["messages"]

        # Resume in fresh pi process -> Turn 2 sees spotless [user1, assistant(fb2), user2]
        rpc2 = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, ["--session", sfile], retry_enabled=True), env)
        rpc2.send({"id": "p2", "type": "prompt", "message": "Pi恢复后第二轮"})
        rpc2.read_until(lambda f: f.get("type") == "agent_settled", timeout=25.0)
        rpc2.close()

        t2_msgs = read_mock_events(tmp, "provider_request")[-1]["messages"]
        assert non_system_roles(t2_msgs) == ["user", "assistant", "user"], t2_msgs
        t2_json = json.dumps(t2_msgs, ensure_ascii=False)
        assert "MAIN_REFUSE_THINK" not in t2_json
        assert "FB1_REFUSE_THINK" not in t2_json
        assert "FALLBACK2_ONE_STEP_OK" in t2_json

    # Part B: Pi default-on half-turn tool call + 2-hop refusal cascade + zero stacked continuations + Turn 2 clean
    with tempfile.TemporaryDirectory(prefix="omp-reroute-pi-half-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        agent_dir = os.path.join(tmp, "agent")
        os.makedirs(sess_dir, exist_ok=True)
        os.makedirs(agent_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_half_turn_cascade"

        rpc = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, retry_enabled=True), env)
        rpc.send({"id": "p1", "type": "prompt", "message": "Pi半程工具调用后拒绝测试"})
        wait_for_messages(
            rpc,
            lambda ms: any(m.get("model") == "fallback-2" for m in ms),
            timeout=15.0,
        )
        st1 = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isStreaming") is False,
            timeout=15.0,
        )
        assert st1["model"]["id"] == "verify-mock-model", st1["model"]
        assert open(os.path.join(tmp, "task-proof.txt")).read() == "TASK_RESULT_PERSISTED"
        assert len(read_mock_events(tmp, "tool_executed")) == 1

        rpc.send({"id": "p2", "type": "prompt", "message": "Pi半程第二轮复检"})
        rpc.read_until(lambda f: f.get("type") == "agent_settled", timeout=25.0)
        rpc.close()

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == [
            "verify-mock-model",
            "verify-mock-model",
            "fallback-1",
            "fallback-2",
            "verify-mock-model",
        ], [r["modelId"] for r in preqs]
        assert non_system_roles(preqs[2]["messages"]) == ["user", "assistant", "toolResult"], preqs[2]["messages"]
        assert non_system_roles(preqs[3]["messages"]) == ["user", "assistant", "toolResult"], preqs[3]["messages"]
        assert "MAIN_STEP2_REFUSE_THINK" not in json.dumps(preqs[3]["messages"], ensure_ascii=False)
        assert "FB1_STEP2_REFUSE_THINK" not in json.dumps(preqs[3]["messages"], ensure_ascii=False)
        # Turn 2 sees ZERO leftover continuations and ZERO refusals!
        assert non_system_roles(preqs[4]["messages"]) == ["user", "assistant", "toolResult", "assistant", "user"], preqs[4]["messages"]
        assert "MAIN_STEP2_REFUSE_THINK" not in json.dumps(preqs[4]["messages"], ensure_ascii=False)
        assert "FB1_STEP2_REFUSE_THINK" not in json.dumps(preqs[4]["messages"], ensure_ascii=False)

    # Part C: Pi exhausted fallback chain withdraws cleanly & restores original model with ZERO infinite loop
    with tempfile.TemporaryDirectory(prefix="omp-reroute-pi-exhausted-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        agent_dir = os.path.join(tmp, "agent")
        os.makedirs(sess_dir, exist_ok=True)
        os.makedirs(agent_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_all_exhausted"

        rpc = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, retry_enabled=True), env)
        rpc.send({"id": "p1", "type": "prompt", "message": "Pi备选耗尽测试"})
        wait_for_messages(
            rpc,
            lambda ms: non_system_roles(ms) == ["user"] and len(read_mock_events(tmp, "provider_request")) == 3,
            timeout=15.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isStreaming") is False,
            timeout=15.0,
        )
        sfile = st["sessionFile"]
        rpc.close()

        assert [r["modelId"] for r in read_mock_events(tmp, "provider_request")] == [
            "verify-mock-model",
            "fallback-1",
            "fallback-2",
        ]
        assert st["model"]["id"] == "verify-mock-model"
        entries = [json.loads(l) for l in open(sfile) if l.strip()]
        recs = [e["data"] for e in entries if e.get("type") == "custom" and e.get("customType") == "omp.reroute.record"]
        assert recs[-1]["action"] == "withdraw_only_exhausted", recs
        branch_json = json.dumps(active_branch_entries(sfile), ensure_ascii=False)
        assert "_REFUSE_THINK" not in branch_json
        print("PASS [pi-1] Pi default-on zero-/reroute tree withdrawal (1-step + half-turn + exhausted + resume) spotless")


def test_pi_2_armed_tree_mode_and_settings_hot_reload():
    # Part A: Pi armed /reroute tree-withdrawal mode (agent_settled + navigateTree) + /reroute off
    with tempfile.TemporaryDirectory(prefix="omp-reroute-pi-tree-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        agent_dir = os.path.join(tmp, "agent")
        os.makedirs(sess_dir, exist_ok=True)
        os.makedirs(agent_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"

        rpc = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, retry_enabled=True), env)
        pi_run_slash_command(rpc, "arm", "/reroute")
        rpc.send({"id": "p1", "type": "prompt", "message": "Pi树撤回级联测试"})
        msgs = wait_for_messages(
            rpc,
            lambda ms: any(m.get("model") == "fallback-2" for m in ms),
            timeout=15.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isStreaming") is False,
            timeout=15.0,
        )
        rpc.close()

        assert non_system_roles(msgs) == ["user", "assistant"], dump_messages(msgs)
        assert "MAIN_REFUSE_THINK" not in json.dumps(msgs, ensure_ascii=False)
        assert "FALLBACK2_ONE_STEP_OK" in json.dumps(msgs, ensure_ascii=False)
        assert st["model"]["id"] == "verify-mock-model"

    # Part B: Pi settings.json / reroute.json live hot-reload WITHOUT restarting pi
    with tempfile.TemporaryDirectory(prefix="omp-reroute-pi-cfg-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        agent_dir = os.path.join(tmp, "agent")
        os.makedirs(sess_dir, exist_ok=True)
        os.makedirs(agent_dir, exist_ok=True)
        settings_path = os.path.join(agent_dir, "settings.json")
        with open(settings_path, "w") as fp:
            json.dump({"reroute": {"enabled": False}}, fp)

        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "retry_one_step_cascade"

        rpc = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, include_flags=False), env)
        rpc.send({"id": "p1", "type": "prompt", "message": "settings.json关闭时不触发"})
        rpc.read_until(lambda f: f.get("type") == "agent_settled", timeout=20.0)
        assert len(read_mock_events(tmp, "judge_request")) == 0

        # Hot-write ~/.pi/agent/reroute.json while pi is still running -> zero restart!
        time.sleep(0.05)
        reroute_cfg_path = os.path.join(agent_dir, "reroute.json")
        with open(reroute_cfg_path, "w") as fp:
            json.dump(
                {
                    "enabled": True,
                    "judge": {"model": "verify-mock/verify-judge-model", "thinking": "off"},
                    "retry": {
                        "enabled": True,
                        "fallbackModels": ["verify-mock/fallback-2"],
                        "restoreOriginalModel": True,
                    },
                },
                fp,
            )

        rpc.request("ns", {"type": "new_session"})
        rpc.send({"id": "p2", "type": "prompt", "message": "热生效直接切fallback-2"})
        wait_for_messages(
            rpc,
            lambda ms: any(m.get("model") == "fallback-2" for m in ms),
            timeout=15.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isStreaming") is False,
            timeout=15.0,
        )
        rpc.close()

        assert st["model"]["id"] == "verify-mock-model", st["model"]
        assert [r["modelId"] for r in read_mock_events(tmp, "provider_request")] == [
            "verify-mock-model",
            "verify-mock-model",
            "fallback-2",
        ]
        print("PASS [pi-2] Pi armed /reroute tree-withdrawal + settings.json/reroute.json live hot-reload")


def test_pi_3_provider_safety_filter_downgrade():
    # Part A: Pi provider safety filter error banner cascade
    with tempfile.TemporaryDirectory(prefix="omp-reroute-pi-safety-banner-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        agent_dir = os.path.join(tmp, "agent")
        os.makedirs(sess_dir, exist_ok=True)
        os.makedirs(agent_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "provider_safety_banner_cascade"

        rpc = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, retry_enabled=True), env)
        rpc.send({"id": "p1", "type": "prompt", "message": "Pi安全过滤横幅测试"})
        msgs = wait_for_messages(
            rpc,
            lambda ms: any(m.get("model") == "fallback-2" for m in ms),
            timeout=15.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isStreaming") is False,
            timeout=15.0,
        )
        rpc.close()

        assert st["model"]["id"] == "verify-mock-model"
        assert [r["modelId"] for r in read_mock_events(tmp, "provider_request")] == [
            "verify-mock-model",
            "fallback-1",
            "fallback-2",
        ]
        assert "FALLBACK2_PROVIDER_FILTER_OK" in json.dumps(msgs, ensure_ascii=False)
        assert "blocked by content safety filters" not in json.dumps(msgs, ensure_ascii=False)
        jreqs = read_mock_events(tmp, "judge_request")
        assert len(jreqs) == 1 and "blocked by content safety filters" not in jreqs[0]["promptText"]

    # Part B: Pi provider safety filter stopReason=error event
    with tempfile.TemporaryDirectory(prefix="omp-reroute-pi-safety-err-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        agent_dir = os.path.join(tmp, "agent")
        os.makedirs(sess_dir, exist_ok=True)
        os.makedirs(agent_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "provider_safety_error_event"

        rpc = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, retry_enabled=True), env)
        rpc.send({"id": "p1", "type": "prompt", "message": "Pi安全过滤错误事件测试"})
        msgs = wait_for_messages(
            rpc,
            lambda ms: any(m.get("model") == "fallback-1" for m in ms),
            timeout=15.0,
        )
        st = wait_for_state(
            rpc,
            lambda d: d.get("model", {}).get("id") == "verify-mock-model" and d.get("isStreaming") is False,
            timeout=15.0,
        )
        rpc.close()

        preqs = read_mock_events(tmp, "provider_request")
        assert [r["modelId"] for r in preqs] == ["verify-mock-model", "fallback-1"], preqs
        assert "blocked by content safety filters" not in json.dumps(preqs[1]["messages"], ensure_ascii=False)
        assert "FALLBACK_PROVIDER_ERROR_OK" in json.dumps(msgs, ensure_ascii=False)
        assert st["model"]["id"] == "verify-mock-model"
        jreqs = read_mock_events(tmp, "judge_request")
        assert len(jreqs) == 1 and "blocked by content safety filters" not in jreqs[0]["promptText"]

    # Part C: Pi normal prose mentioning filter phrase must NOT be withdrawn
    with tempfile.TemporaryDirectory(prefix="omp-reroute-pi-safety-prose-") as tmp:
        sess_dir = os.path.join(tmp, "sessions")
        agent_dir = os.path.join(tmp, "agent")
        os.makedirs(sess_dir, exist_ok=True)
        os.makedirs(agent_dir, exist_ok=True)
        env = os.environ.copy()
        env["VERIFY_OUT_DIR"] = tmp
        env["VERIFY_SCENARIO"] = "provider_safety_prose_control"

        rpc = RpcHarness(base_pi_mock_cmd(sess_dir, agent_dir, retry_enabled=True), env)
        rpc.send({"id": "p1", "type": "prompt", "message": "讨论报错文本"})
        rpc.read_until(lambda f: f.get("type") == "agent_settled", timeout=20.0)
        gm, _ = rpc.request("gm", {"type": "get_messages"})
        rpc.close()
        assert non_system_roles(gm["messages"]) == ["user", "assistant"]
        assert "blocked by content safety filters" in json.dumps(gm["messages"], ensure_ascii=False)
        assert [r["modelId"] for r in read_mock_events(tmp, "provider_request")] == ["verify-mock-model"]
        assert len(read_mock_events(tmp, "judge_request")) == 1
        print("PASS [pi-3] Pi provider safety filter banner/error downgrade + prose control kept")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "mock"
    if mode in ("all", "mock"):
        test_1_armed_llm_half_turn_and_resume()
        test_2_turn2_direct_user_parent_refusal()
        test_3_unarmed_context_fallback_and_manual_withdraw()
        test_4_normal_and_technical_error_untouched()
        test_5_manual_force_withdraw()
        test_6_custom_command_names_via_config()
        test_7_live_prompt_hot_reload()
        test_8_marker_mode_backward_compat()
        test_9_tui_shortcut_arm_and_llm_auto_withdraw()
        test_9b_retry_one_step_cascade_and_restore()
        test_9c_retry_half_turn_cascade_and_no_stacked_continue()
        test_9d_retry_exhausted_and_restore_stay_modes()
        test_9e_default_on_rpc_zero_cmd_and_toggle_off()
        test_9f_acp_default_on_cascade_half_turn_and_exhausted()
        test_9g_omp_settings_plugins_ui_and_config_yml()
        test_9h_provider_safety_filter_downgrade()
        test_9i_default_on_tui_zero_cmd_visual_clean_and_print_mode()
        if shutil.which("pi"):
            test_pi_1_default_on_one_step_half_turn_and_resume()
            test_pi_2_armed_tree_mode_and_settings_hot_reload()
            test_pi_3_provider_safety_filter_downgrade()
    if mode == "pi":
        test_pi_1_default_on_one_step_half_turn_and_resume()
        test_pi_2_armed_tree_mode_and_settings_hot_reload()
        test_pi_3_provider_safety_filter_downgrade()
    if mode in ("all", "real"):
        test_10_real_judge_refusal_half_turn()
        test_11_real_judge_non_refusal_control()
        test_12_real_auto_switch_and_restore()
        test_13_real_acp_default_on_global_discovery()
    print("ALL VERIFICATIONS PASSED")


if __name__ == "__main__":
    main()
