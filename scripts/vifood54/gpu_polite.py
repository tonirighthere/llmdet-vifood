#!/usr/bin/env python3
"""
scripts/vifood54/gpu_polite.py — chạy hàng đợi job GPU kiểu "nhường": GPU rảnh thì chạy, có người cần thì tự dừng,
người ta xong thì tự chạy lại (train tiếp từ checkpoint gần nhất nhờ AUTO_RESUME=1 trong mmdet_train.py).

    python scripts/vifood54/gpu_polite.py --name q2811 -- \
        "BOOT=0 bash scripts/vifood54/run_llm_retest_en.sh b0" \
        "BOOT=0 bash scripts/vifood54/run_llm_retest_en.sh b1l" \
        "BOOT=0 bash scripts/vifood54/run_ov_variant.sh goc"

Mỗi lệnh chạy tới khi tự kết thúc (thành công hay lỗi đều sang lệnh sau; lỗi ghi vào log). Lệnh bị dừng để nhường GPU
thì được chạy lại nguyên văn: các script của dự án bỏ qua bước đã xong, mmdet_train.py tự resume.

Khi nào DỪNG job của mình (chỉ khi job đang giữ bộ nhớ GPU):
  - có file cờ --flag (mặc định <repo>/NHUONG_GPU): người khác `touch NHUONG_GPU` để xin GPU ngay;
  - bộ nhớ GPU người khác dùng tăng thêm >= --grow-mb so với mốc lúc mình bắt đầu (có người mở job mới / job lớn lên);
  - xuất hiện tiến trình GPU mới của người khác dùng >= --new-proc-mb;
  - GPU còn trống < --min-free-mb trong khi bộ nhớ người khác đã tăng so với mốc (sắp OOM cho họ).
Khi nào CHẠY LẠI: không có file cờ, và trống (= tổng − người khác) >= --need-mb + --margin-mb liên tục --stable-min phút.
Dừng = SIGINT cả nhóm tiến trình, sau 90 giây chưa thoát thì SIGKILL.

Trạng thái: <repo>/llmdet_vietnamese_food/work_dirs/gpu_polite_<name>.status (1 dòng) và .log (chi tiết).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def now() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')


def gpu_state() -> tuple[int, int, dict[int, int]] | None:
    """(tổng MiB, đã dùng MiB, {pid: MiB}) của GPU 0; None nếu nvidia-smi lỗi."""
    try:
        tot, used = subprocess.check_output(
            ['nvidia-smi', '-i', '0', '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits'],
            text=True, timeout=30).strip().split(',')
        apps = subprocess.check_output(
            ['nvidia-smi', '-i', '0', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            text=True, timeout=30)
    except Exception:
        return None
    procs = {}
    for line in apps.strip().splitlines():
        try:
            pid, mem = (int(x) for x in line.split(','))
            procs[pid] = mem
        except ValueError:
            pass
    return int(tot), int(used), procs


def mine(pid: int, pgid: int | None) -> bool:
    if pgid is None:
        return False
    try:
        return os.getpgid(pid) == pgid
    except OSError:
        return False


class Polite:
    def __init__(self, a):
        self.a = a
        wd = os.path.join(ROOT, 'llmdet_vietnamese_food', 'work_dirs')
        self.status_path = os.path.join(wd, f'gpu_polite_{a.name}.status')
        self.log_path = os.path.join(wd, f'gpu_polite_{a.name}.log')

    def log(self, msg: str) -> None:
        line = f'[{now()}] {msg}'
        print(line, flush=True)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    def status(self, msg: str) -> None:
        with open(self.status_path, 'w', encoding='utf-8') as f:
            f.write(f'[{now()}] {msg}\n')

    def split(self, st, pgid):
        tot, used, procs = st
        ours = sum(m for p, m in procs.items() if mine(p, pgid))
        foreign_procs = {p: m for p, m in procs.items() if not mine(p, pgid)}
        return tot, used, ours, used - ours, foreign_procs

    def wait_free(self, label: str, stable_min: float) -> None:
        """Chờ tới khi GPU đủ trống liên tục stable_min phút và không có cờ nhường."""
        a, ok_since, last_note = self.a, None, 0.0
        while True:
            st = gpu_state()
            flag = os.path.exists(a.flag)
            if st is not None and not flag:
                tot, used, _ = st
                free = tot - used
                if free >= a.need_mb + a.margin_mb:
                    ok_since = ok_since or time.time()
                    if time.time() - ok_since >= stable_min * 60:
                        return
                else:
                    ok_since = None
            else:
                ok_since = None
            if time.time() - last_note > 600:
                why = 'có file cờ nhường' if flag else (f'GPU trống {st[0] - st[1]} MiB' if st else 'nvidia-smi lỗi')
                self.log(f'chờ GPU cho "{label}": {why}; cần >= {a.need_mb + a.margin_mb} MiB trong {stable_min} phút')
                self.status(f'CHỜ GPU ({why}) trước: {label}')
                last_note = time.time()
            time.sleep(a.poll)

    def stop(self, proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        for _ in range(90):
            if proc.poll() is not None:
                return
            time.sleep(1)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

    def run_one(self, cmd: str, k: int, n: int) -> int:
        """Chạy 1 lệnh tới khi nó tự kết thúc; bị nhường thì chờ rồi chạy lại. Trả về mã thoát."""
        a, attempt = self.a, 0
        while True:
            attempt += 1
            # lần đầu (lệnh trước vừa xong bình thường): chỉ cần GPU trống ngay; sau khi nhường: chờ ổn định stable_min phút
            self.wait_free(cmd, a.stable_min if attempt > 1 else 0.5)
            st = gpu_state()
            base_foreign = (st[1] if st else 0)          # chưa có tiến trình của mình -> toàn bộ là người khác
            base_pids = set(st[2]) if st else set()
            env = dict(os.environ, AUTO_RESUME='1')
            self.log(f'[{k}/{n}] chạy (lần {attempt}): {cmd} | mốc người khác {base_foreign} MiB')
            self.status(f'ĐANG CHẠY [{k}/{n}] lần {attempt}: {cmd}')
            proc = subprocess.Popen(cmd, shell=True, cwd=ROOT, env=env, start_new_session=True,
                                    executable='/bin/bash')
            pgid = proc.pid
            t_start = time.time()
            reason = None
            while proc.poll() is None:
                time.sleep(a.poll)
                if proc.poll() is not None:
                    break
                st = gpu_state()
                if st is None:
                    continue
                tot, used, ours, foreign, fprocs = self.split(st, pgid)
                base_foreign = min(base_foreign, foreign)   # người khác giảm -> hạ mốc, để lần tăng sau vẫn bắt được
                if ours < 300:
                    continue                                # bước CPU (sinh pseudo-box, bootstrap...): không cần nhường
                new = {p: m for p, m in fprocs.items() if p not in base_pids and m >= a.new_proc_mb}
                if os.path.exists(a.flag):
                    reason = f'có file cờ {a.flag}'
                elif foreign - base_foreign >= a.grow_mb:
                    reason = f'người khác tăng {foreign - base_foreign} MiB (mốc {base_foreign}, nay {foreign})'
                elif new:
                    reason = f'tiến trình GPU mới của người khác: {new}'
                elif tot - used < a.min_free_mb and foreign > base_foreign + 200:
                    reason = f'GPU chỉ còn {tot - used} MiB trống, người khác đang tăng'
                if reason:
                    break
                base_pids |= set(p for p in fprocs if fprocs[p] < a.new_proc_mb)   # tiến trình nhỏ: coi là nền
            if reason is None:
                rc = proc.returncode
                self.log(f'[{k}/{n}] kết thúc, mã thoát {rc}: {cmd}')
                return rc
            self.log(f'[{k}/{n}] NHƯỜNG GPU: {reason} -> dừng job, sẽ chạy lại khi rảnh')
            self.status(f'ĐÃ NHƯỜNG GPU ({reason}); chờ chạy lại: {cmd}')
            self.stop(proc)
            self.quarantine(t_start)
            time.sleep(60)

    def quarantine(self, since: float) -> None:
        """Job bị dừng giữa lúc ghi checkpoint -> file .pth cụt. Đổi tên file hỏng thành .corrupt để script không coi bước
        đó là đã xong (vd kiểm tra [ -f iter_16000.pth ]) và AUTO_RESUME lùi về checkpoint trước."""
        import glob
        import zipfile
        wd = os.path.join(ROOT, 'llmdet_vietnamese_food', 'work_dirs')
        for p in glob.glob(os.path.join(wd, '**', '*.pth'), recursive=True):
            try:
                if os.path.getmtime(p) < since - 60:
                    continue
                with zipfile.ZipFile(p) as z:
                    z.namelist()
            except FileNotFoundError:
                continue                                    # bị max_keep_ckpts xóa giữa chừng
            except (zipfile.BadZipFile, OSError, EOFError):
                try:
                    os.replace(p, p + '.corrupt')
                    self.log(f'checkpoint hỏng (bị dừng lúc đang ghi) -> {p}.corrupt')
                except OSError as e:
                    self.log(f'!! không đổi tên được checkpoint hỏng {p}: {e}')

    def main(self, cmds: list[str]) -> None:
        self.log(f'bắt đầu hàng đợi {self.a.name}: {len(cmds)} lệnh; cờ nhường: {self.a.flag}')
        for k, cmd in enumerate(cmds, 1):
            rc = self.run_one(cmd, k, len(cmds))
            if rc != 0:
                self.log(f'!! lệnh {k} lỗi (mã {rc}); vẫn chạy lệnh sau')
        self.log('XONG hàng đợi')
        self.status('XONG hàng đợi')


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', required=True)
    p.add_argument('--flag', default=os.path.join(ROOT, 'NHUONG_GPU'))
    p.add_argument('--need-mb', type=int, default=13000, help='bộ nhớ job cần (B5 ~11-13 GB, OD ~10 GB)')
    p.add_argument('--margin-mb', type=int, default=1500)
    p.add_argument('--stable-min', type=float, default=10)
    p.add_argument('--grow-mb', type=int, default=2000)
    p.add_argument('--new-proc-mb', type=int, default=1000)
    p.add_argument('--min-free-mb', type=int, default=1500)
    p.add_argument('--poll', type=float, default=20)
    p.add_argument('cmds', nargs='+')
    return p.parse_args()


if __name__ == '__main__':
    args = parse()
    cmds = [c for c in args.cmds if c != '--']
    if not cmds:
        sys.exit('chưa có lệnh nào')
    Polite(args).main(cmds)
