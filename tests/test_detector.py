from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from aether.detector import decode, letterbox


class DetectorGeometryTest(unittest.TestCase):
    def test_rgb_padding_and_translation(self):
        image = np.full((320,640,3),[15,30,240],dtype=np.uint8)
        stub = SimpleNamespace(resize=lambda image, *_args, **_kwargs:image,INTER_LINEAR=1)
        with patch.dict(sys.modules,{"cv2":stub}):
            tensor, transform = letterbox(image)
        self.assertEqual(tensor.shape,(1,3,640,640))
        self.assertEqual(transform,(0,160,1.,1.))
        np.testing.assert_allclose(tensor[0,:,160,0],np.array([240,30,15])/255)
        np.testing.assert_allclose(tensor[0,:,0,0],114/255)

    def test_crop_halo_uses_half_open_local_ownership(self):
        predictions=np.zeros((1,14,8400),dtype=np.float32)
        predictions[0,0:4,0]=[100,120,40,20]
        predictions[0,7,0]=.90
        predictions[0,0:4,1]=[200,120,40,20]
        predictions[0,7,1]=.90
        stub = SimpleNamespace(dnn=SimpleNamespace(NMSBoxesBatched=lambda *args:[0]))
        with patch.dict(sys.modules,{"cv2":stub}):
            left = decode(predictions,(0,0,1,1),(10,20,650,660),(10,20,210,660))
            right = decode(predictions,(0,0,1,1),(10,20,650,660),(210,20,650,660))
        self.assertEqual((left[0].kind,left[0].box),(4,(90.,130.,40.,20.)))
        self.assertEqual((right[0].kind,right[0].box),(4,(190.,130.,40.,20.)))
