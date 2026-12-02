from utils import config

import os

from create_new_model import print_module_info, seed_and_get_module_serial_num


model_name = "edm2_dae_p14c"
model_path = os.path.join(config.MODELS_PATH, model_name)

print(f"Saving new modules to {model_path}...")

#from modules.embeddings.clap import CLAP_Config, CLAP_Embedding
#embedding = CLAP_Embedding(CLAP_Config())
#embedding.save_pretrained(model_path, subfolder="embedding")

from modules.daes.dae_edm2_q432c import DAE, DAE_Config

#from modules.unets.unet_edm2_p6 import UNetConfig
#unet_cfg = UNetConfig(num_layers_per_block=12, in_channels_emb=0)

#from modules.unets.unet_edm2_q432 import UNetConfig
#unet_cfg = UNetConfig()

#unet_cfg=None

seed = int("f0e772f6a051ff0a", 16)
serial = seed_and_get_module_serial_num(seed)
dae = DAE(DAE_Config(latents_img_brightness=1,
                     latents_img_contrast=1,
                     latents_img_saturation=1.8,
                     latents_img_gamma=2,
                     num_recon_logvars=0))

dae.config.serial_num = serial
print_module_info(dae, "dae")

if input("Save module? (y/n) ").lower() == 'y':
    dae.save_pretrained(model_path, subfolder="dae")
    print(f"Saved model to {model_path}/dae")



from modules.unets.unet_edm2_q432_ddec import UNet, UNetConfig
seed = int("f0e772f6a051ff0a", 16)
serial = seed_and_get_module_serial_num(seed)
ddecp = UNet(UNetConfig(in_channels=4, out_channels=4))
ddecp.config.serial_num = serial
print_module_info(ddecp, "ddecp")

if input("Save module? (y/n) ").lower() == 'y':
    ddecp.save_pretrained(model_path, subfolder="ddecp")
    print(f"Saved model to {model_path}/ddecp")


"""
from modules.unets.unet_edm2_q432_ddec import UNet, UNetConfig
serial = seed_and_get_module_serial_num()
ddecm = UNet(UNetConfig())
ddecm.config.serial_num = serial
print_module_info(ddecm, "ddecm")

if input("Save module? (y/n) ").lower() == 'y':
    ddecm.save_pretrained(model_path, subfolder="ddecm")
    print(f"Saved model to {model_path}/ddecm")
"""

exit()

from modules.unets.unet_edm2_p6 import UNet, UNetConfig
unet = UNet(UNetConfig(num_layers_per_block=18))

#from modules.unets.unet_edm2_q432 import UNet, UNetConfig
#unet = UNet(UNetConfig())

serial = seed_and_get_module_serial_num()
unet.config.serial_num = serial
print_module_info(unet, "unet")

if input("Save module? (y/n) ").lower() == 'y':
    unet.save_pretrained(model_path, subfolder="unet")
    print(f"Saved model to {model_path}/unet")