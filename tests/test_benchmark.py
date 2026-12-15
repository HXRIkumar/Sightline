from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from aether import benchmark as job


class CheckpointsTest(unittest.TestCase):
    def test_usage_timeout_after_release_only_retries_the_read(self):
        with tempfile.TemporaryDirectory() as d:
            state=Path(d)
            calls=[]
            def cli(*args,**kwargs):
                calls.append(args[0])
                if calls==["new","usage"]:
                    raise subprocess.TimeoutExpired("usage",45)
            with patch.object(job,"cli",side_effect=cli), patch.object(
                    job.subprocess,"run",return_value=subprocess.CompletedProcess([],0,"","")) as stop:
                with job.allocated(state) as name:
                    self.assertTrue((state/"owned-session.json").is_file())
                self.assertEqual(calls,["new","usage","usage"])
                self.assertEqual(stop.call_count,1)
                self.assertEqual(stop.call_args.args[0][-1],name)
                self.assertFalse((state/"owned-session.json").exists())

    def test_partial_and_corrupt_downloads_are_not_promoted(self):
        base={"scene":"junction","count":12,"total":213,"budget":2,"threshold":.28,
              "signature":"x"*64,"modules":{}}
        for stage in ("upload","download"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as temp:
                root=Path(temp)
                state=root/".aether"
                state.mkdir()
                directory=root/"runs/junction/pilot"/base["signature"][:16]
                directory.mkdir(parents=True)
                previous=directory/"full.json.gz"
                previous.write_bytes(b"previous work")
                cli=root/"colab"
                cli.touch()
                calls=[]

                def local_cli(*args, **kwargs):
                    calls.append(args)
                    if args[0]=="download" and str(args[-1]).endswith(".download"):
                        Path(args[-1]).write_bytes(b"corrupted result")

                def staging(*args):
                    if stage=="upload":
                        raise subprocess.CalledProcessError(2,"upload")
                    return "remote","remote"

                def release(args, **kwargs):
                    calls.append(tuple(args[1:]))
                    return subprocess.CompletedProcess(args,0,"Session terminated","")

                def cached(path, spec, mode):
                    return {"metrics":{}} if path==previous else None

                with patch.multiple(job, ROOT=root, RUNS=root/"runs", CLI=cli, cli=local_cli,
                                    stage=staging,worker=lambda *args:None,load_cached=cached):
                    with patch.object(job.subprocess,"run",side_effect=release):
                        with self.assertRaises((subprocess.CalledProcessError,OSError)):
                            job.benchmark(base,("full","adaptive"))
                self.assertEqual(previous.read_bytes(),b"previous work")
                self.assertFalse((directory/"adaptive.json.gz").exists())
                self.assertFalse((state/"owned-session.json").exists())
                new=next(x for x in calls if x[0]=="new")
                stop=next(x for x in calls if x[0]=="stop")
                self.assertEqual(new[2],stop[2])
                self.assertIn(("usage",),calls)
