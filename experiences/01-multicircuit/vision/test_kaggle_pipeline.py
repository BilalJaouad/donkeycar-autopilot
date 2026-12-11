"""Synthetic end-to-end checks; never train or activate a production model."""
import hashlib,json,subprocess,sys,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
import torch
from .model import Pilot
from .kaggle_train import Frames,BalancedSampler
from .verify_kaggle_dataset import verify


def fixture(root):
    root.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(5)
    scenes=['generated_track','circuit_launch','warehouse']
    for split in ('train','validation','test'):
        folder=root/split;folder.mkdir();n=12 if split=='train' else 6
        images=rng.integers(0,256,(n,64,96,3),dtype=np.uint8)
        rows=[]
        for i,im in enumerate(images):
            original=root/f'{split}-{i}.jpg';original.write_bytes(b'test fixture placeholder')
            rows.append(dict(scene=scenes[i%3],session=f'{split}-{i%3}',seconds=i*.1,steering=.1,
                image=original.name,sha256=hashlib.sha256(im.tobytes()).hexdigest()))
        np.save(folder/'images.npy',images);np.save(folder/'labels.npy',np.full((n,2),.1,dtype=np.float32))
        np.save(folder/'masks.npy',np.ones((n,2),dtype=np.float32));np.save(folder/'history.npy',np.repeat(np.arange(n)[:,None],3,1))
        (folder/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (root/'audit.json').write_text(json.dumps(dict(scenes=scenes,synthetic_test_fixture=True)))


class KaggleTests(unittest.TestCase):
    def test_sampler_two_rank_schedule(self):
        with tempfile.TemporaryDirectory() as temp:
            data=Path(temp)/'data';fixture(data);verify(data)
            frames=Frames(data/'train')
            a=BalancedSampler(frames,0,2);b=BalancedSampler(frames,1,2)
            self.assertEqual(len(list(a)),6);self.assertEqual(len(list(b)),6)
            self.assertEqual(list(a),list(a))
            before=list(a);a.epoch=1;self.assertNotEqual(before,list(a))

    def test_cpu_train_distill_resume_export_load(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';fixture(data);runs=root/'runs'
            base=[sys.executable,'-m','vision.kaggle_train','--data',str(data),'--cpu','--batch','4','--workers','0']
            subprocess.run(base+['--out',str(runs/'teacher'),'--epochs','1'],check=True)
            subprocess.run(base+['--out',str(runs/'teacher'),'--epochs','2','--resume'],check=True)
            subprocess.run(base+['--out',str(runs/'student'),'--architecture','steering_cnn','--epochs','1','--teacher',str(runs/'teacher/best.pt')],check=True)
            subprocess.run([sys.executable,'-m','vision.kaggle_finish','--data',str(data),'--runs',str(runs),'--cpu'],check=True)
            with zipfile.ZipFile(root/'donkey-models-return.zip') as z:
                hashes=json.loads(z.read('SHA256.json'))
                for name,digest in hashes.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)
            for name in ('teacher','student'):
                pilot=Pilot(runs/name/'best.pt')
                self.assertTrue(np.isfinite(pilot.predict(np.zeros((120,160,3),dtype=np.uint8))))
            last=torch.load(runs/'teacher/last.pt',weights_only=True,map_location='cpu')
            self.assertEqual(last['epoch'],2)


if __name__=='__main__':unittest.main()
