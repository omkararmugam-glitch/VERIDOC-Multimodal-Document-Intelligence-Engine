"""Monitor local CLI workers, terminating the process tree on resource limits."""
import os
import subprocess
import sys
import time
import psutil


def stop_tree(process):
    try:
        parent=psutil.Process(process.pid)
        children=parent.children(recursive=True)
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.Error:
                pass
        parent.terminate()
        _,alive=psutil.wait_procs([parent,*children],timeout=2)
        for item in alive:
            try:
                item.kill()
            except psutil.Error:
                pass
    except psutil.NoSuchProcess:
        pass
    process.wait()


def run_guarded(command, timeout, max_rss_bytes, env=None):
    process=subprocess.Popen(command,env=env)
    start=time.monotonic()
    try:
        monitored=psutil.Process(process.pid)
        while process.poll() is None:
            if time.monotonic()-start>timeout:
                stop_tree(process)
                print("VERIDOC worker exceeded the execution limit",file=sys.stderr)
                return 124
            try:
                workers=[monitored,*monitored.children(recursive=True)]
                rss=0
                for worker in workers:
                    try:
                        rss+=worker.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                if rss>max_rss_bytes:
                    stop_tree(process)
                    print("VERIDOC worker exceeded the memory budget",file=sys.stderr)
                    return 125
            except psutil.NoSuchProcess:
                break
            time.sleep(0.15)
        return process.wait()
    except KeyboardInterrupt:
        stop_tree(process)
        return 130


def entrypoint():
    from .cli import main
    from .core import profile
    args=sys.argv[1:]
    protected={"process","extract","ask","tables","vision","receipt","handwriting","tablevision","chartqa","tamper","validate","review","correct"}
    digit_recognition = len(args)>1 and args[:2]==["digits","recognize"]
    if not args or (args[0] not in protected and not digit_recognition) or os.environ.get("VERIDOC_WORKER")=="1":
        main()
        return
    name="smoke" if args[0] in {"vision","handwriting","tamper","tablevision","chartqa"} else "laptop"
    for index,arg in enumerate(args):
        if arg=="--profile" and index+1<len(args):
            name=args[index+1]
        elif arg.startswith("--profile="):
            name=arg.split("=",1)[1]
    if name not in {"smoke","laptop","extended"}:
        main()
        return
    limits=profile(name)
    # Leave headroom for the operating system and concurrent laptop applications.
    available=psutil.virtual_memory().available
    budget=min(limits["max_worker_rss_mib"]*2**20,max(512*2**20,available-256*2**20))
    env=dict(os.environ,VERIDOC_WORKER="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUTF8="1")
    raise SystemExit(run_guarded([sys.executable,"-m","veridoc.cli",*args],limits["worker_timeout"],budget,env))
