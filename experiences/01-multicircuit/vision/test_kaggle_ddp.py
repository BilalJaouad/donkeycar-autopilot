"""Exercise real two-process DDP on CPU/Gloo, without requiring CUDA."""
import json,os,socket,subprocess,sys,tempfile
from pathlib import Path
from .test_kaggle_pipeline import fixture


def main():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);data=root/'data';fixture(data)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        processes=[]
        try:
            for rank in range(2):
                env=dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),WORLD_SIZE='2',RANK=str(rank),LOCAL_RANK=str(rank),USE_LIBUV='0')
                args=[sys.executable,'-m','vision.kaggle_train','--data',str(data),'--out',str(root/'ddp'),
                    '--architecture','steering_cnn','--cpu','--batch','2','--workers','0','--epochs','1']
                processes.append(subprocess.Popen(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True))
            for rank,process in enumerate(processes):
                out,err=process.communicate(timeout=90)
                if process.returncode:raise RuntimeError(f'Rank {rank} failed:\n{out}\n{err}')
            history=json.loads((root/'ddp/history.json').read_text())
            assert len(history)==1
            print(json.dumps(dict(ok=True,world_size=2,backend='gloo',device='cpu',epoch=history[0]['epoch'])))
        finally:
            for process in processes:
                if process.poll() is None:process.kill();process.wait()


if __name__=='__main__':main()
