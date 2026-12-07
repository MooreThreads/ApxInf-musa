import contextlib
import copy
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import resources as r

class ResourcesTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.bundle=self.root/'bundle';self.bundle.mkdir()
        self.ck=self.root/'ck';self.ck.mkdir();(self.ck/'model.safetensors').write_bytes(b'checkpoint')
        (self.ck/'config.yaml').write_text('dataloader: {normalize_mode: null}')
        self.cfg=self.root/'config.yaml';self.cfg.write_text('inference: {}')
        self.inp=self.root/'input';self.inp.mkdir();(self.inp/'conditions.json').write_text('{}');(self.inp/'first_frame.png').write_bytes(b'png')
        self.ref=self.root/'reference';(self.ref/'openwam').mkdir(parents=True);(self.ref/'openwam/a.py').write_text('x=1')
        (self.bundle/'x.bin').write_bytes(b'12')
        self.m={'schema':r.SCHEMA,'contract':copy.deepcopy(r.CONTRACT),'checkpoint_name':'model.safetensors',
                'weight_verification':{'verified':True},'normalizer':{'mode':'none','output':'raw_model_actions'},
                'inventory':{'x.bin':{'bytes':2,'sha256':r.sha256(self.bundle/'x.bin')}},
                'checkpoint_sha256':r.sha256(self.ck/'model.safetensors'),'checkpoint_config_sha256':r.sha256(self.ck/'config.yaml'),
                'config_sha256':r.sha256(self.cfg),'conditions_sha256':r.sha256(self.inp/'conditions.json'),
                'first_frame_sha256':r.sha256(self.inp/'first_frame.png'),'reference_source_sha256':r.tree_digest(self.ref)}
        self.guard=patch.object(r,'native_sizes',return_value={'x.bin':2});self.guard.start();self.addCleanup(self.guard.stop)
    def check(self):
        (self.bundle/'manifest.json').write_text(json.dumps(self.m))
        return r.validate(self.bundle,checkpoint_dir=self.ck,config=self.cfg,input_dir=self.inp,reference_source=self.ref)
    def test_valid(self): self.assertEqual(self.check()['normalizer']['output'],'raw_model_actions')
    def test_wrong_checkpoint(self):
        (self.ck/'model.safetensors').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'checkpoint_sha256'):self.check()
    def test_wrong_config(self):
        self.cfg.write_text('different')
        with self.assertRaisesRegex(ValueError,'config_sha256'):self.check()
    def test_wrong_checkpoint_config(self):
        (self.ck/'config.yaml').write_text('different')
        with self.assertRaisesRegex(ValueError,'checkpoint_config'):self.check()
    def test_wrong_prompt(self):
        (self.inp/'conditions.json').write_text('{"prompt":"new task"}')
        with self.assertRaisesRegex(ValueError,'conditions'):self.check()
    def test_wrong_image(self):
        (self.inp/'first_frame.png').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError,'first_frame'):self.check()
    def test_modified_reference(self):
        (self.ref/'openwam/a.py').write_text('x=2')
        with self.assertRaisesRegex(ValueError,'reference source'):self.check()
    def test_missing_weight(self):
        (self.bundle/'x.bin').unlink()
        with self.assertRaisesRegex(ValueError,'integrity'):self.check()
    def test_corrupt_weight(self):
        (self.bundle/'x.bin').write_bytes(b'34')
        with self.assertRaisesRegex(ValueError,'integrity'):self.check()
    def test_contract_size_cannot_be_redefined_by_manifest(self):
        self.m['inventory']['x.bin']['bytes']=4
        with self.assertRaisesRegex(ValueError,'invalid native tensor'):self.check()
    def test_shape(self):
        self.m['contract']['action_tokens']=31
        with self.assertRaisesRegex(ValueError,'contract'):self.check()
    def test_dtype(self):
        self.m['contract']['dtype']='float32'
        with self.assertRaisesRegex(ValueError,'contract'):self.check()
    def test_no_source_verification(self):
        self.m['weight_verification']['verified']=False
        with self.assertRaisesRegex(ValueError,'verification'):self.check()
    def test_normalizer_missing(self):
        self.m['normalizer']={'mode':'checkpoint','sha256':'x'}
        with self.assertRaisesRegex(ValueError,'normalizer'):self.check()
    def test_normalizer_changed(self):
        stats=self.ck/'normalization_stats.npy';stats.write_bytes(b'old');self.m['normalizer']={'mode':'checkpoint','sha256':r.sha256(stats)};stats.write_bytes(b'new')
        with self.assertRaisesRegex(ValueError,'normalizer'):self.check()
    def test_raw_contract_explicit(self):
        self.m['normalizer']={'mode':'none'}
        with self.assertRaisesRegex(ValueError,'raw action'):self.check()
    def test_path_escape(self):
        self.m['checkpoint_name']='../secret'
        with self.assertRaisesRegex(ValueError,'unsafe'):self.check()
    def test_symlink_escape(self):
        (self.bundle/'escape').symlink_to(self.root,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'escapes'):r.checked_path(self.bundle,'escape/file')

    def test_same_bytes_wrong_rope_dtype(self):
        key='shared/v_rope_cos.bin';self.guard.stop()
        with patch.object(r,'native_sizes',return_value={key:276480}):
            self.m['inventory']={key:{'bytes':276480,'dtype':'torch.bfloat16','shape':[1080,128]}}
            with self.assertRaisesRegex(ValueError,'dtype/shape'):self.check()
    def test_same_bytes_wrong_rope_shape(self):
        key='shared/v_rope_cos.bin';self.guard.stop()
        with patch.object(r,'native_sizes',return_value={key:276480}):
            self.m['inventory']={key:{'bytes':276480,'dtype':'torch.float32','shape':[540,128]}}
            with self.assertRaisesRegex(ValueError,'dtype/shape'):self.check()

class HelpTest(unittest.TestCase):
    def test_help_does_not_import_torch(self):
        for name in ['prepare.py','benchmark.py']:
            with self.subTest(name=name),patch.dict(sys.modules,{'torch':None}),patch.object(sys,'argv',[name,'--help']),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:runpy.run_path(str(Path(__file__).with_name(name)),run_name='__main__')
                self.assertEqual(exc.exception.code,0)

class ExitStatusTest(unittest.TestCase):
    def test_failed_precision_gate_is_nonzero(self):
        import types
        with tempfile.TemporaryDirectory() as tmp:
            lib=Path(tmp)/'fake.so';lib.touch()
            argv=['benchmark.py','--resources',tmp,'--checkpoint-dir',tmp,'--config',tmp,'--input-dir',tmp,'--reference-source',tmp,'--library',str(lib),'--out',str(Path(tmp)/'out')]
            fake=types.ModuleType('benchmark_impl');fake.main=lambda:1
            modules={'common':types.ModuleType('common'),'runtime':types.ModuleType('runtime'),'benchmark_impl':fake}
            with patch.dict(sys.modules,modules),patch.object(sys,'argv',argv),patch.object(r,'validate',return_value={'seed':42,'checkpoint_name':'model.safetensors'}):
                with self.assertRaises(SystemExit) as exc:runpy.run_path(str(Path(__file__).with_name('benchmark.py')),run_name='__main__')
                self.assertEqual(exc.exception.code,1)



class BenchmarkArgumentsTest(unittest.TestCase):
    def test_invalid_requests_fail_before_resource_validation(self):
        bad = [("--warmup", "-1"), ("--repeats", "0"), ("--repeats", "-1"),
               ("--modes", ""), ("--modes", "baseline,baseline"), ("--modes", "unknown")]
        for option, value in bad:
            with self.subTest(option=option, value=value), tempfile.TemporaryDirectory() as tmp:
                argv = ["benchmark.py", "--path", "ref"]
                for name in ("resources", "checkpoint-dir", "config", "input-dir", "reference-source"):
                    argv += ["--" + name, tmp]
                argv += ["--out", str(Path(tmp)/"out"), option, value]
                with patch.object(sys, "argv", argv), patch.object(r, "validate", side_effect=AssertionError("resource validation reached")), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        runpy.run_path(str(Path(__file__).with_name("benchmark.py")), run_name="__main__")
                    self.assertEqual(exc.exception.code, 2)

if __name__=='__main__':unittest.main()
