import unittest,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vipmae_final.features.he_encoders import extract_he_features,HOPTIMUS_MEAN,HOPTIMUS_STD
class Fake(torch.nn.Module):
 def __init__(self,n=261):
  super().__init__();self.n=n;self._vipmae_he_metadata={'name':'hoptimus0','mean':list(HOPTIMUS_MEAN),'std':list(HOPTIMUS_STD)};self.received=None
 def forward_features(self,x):
  self.received=x;return torch.arange(self.n,dtype=torch.float32)[None,:,None].expand(x.shape[0],self.n,1536)
class EncoderContracts(unittest.TestCase):
 def test_spatial_tokens_exclude_cls_and_four_registers(self):
  m=Fake();z=extract_he_features(m,torch.zeros(2,3,224,224),torch.device('cpu'));self.assertEqual(tuple(z.shape),(2,256,1536));self.assertEqual(z[0,0,0],5);self.assertEqual(z[0,-1,0],260)
 def test_official_preprocessing(self):
  m=Fake();extract_he_features(m,torch.ones(1,3,224,224),torch.device('cpu'));expected=(1-torch.tensor(HOPTIMUS_MEAN))/torch.tensor(HOPTIMUS_STD);torch.testing.assert_close(m.received[0,:,0,0],expected)
 def test_wrong_prefix_layout_fails(self):
  with self.assertRaises(ValueError):extract_he_features(Fake(265),torch.zeros(1,3,224,224),torch.device('cpu'))
 def test_frozen_contract(self):
  with self.assertRaises(ValueError):extract_he_features(Fake(),torch.zeros(1,3,224,224),torch.device('cpu'),True)
if __name__=='__main__':unittest.main(verbosity=2)
