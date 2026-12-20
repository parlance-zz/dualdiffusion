from utils import config

import os

from create_new_model import print_module_info, seed_and_get_module_serial_num


model_name = "edm2_dae_p14c"
model_path = os.path.join(config.MODELS_PATH, model_name)

print(f"Saving new modules to {model_path}...")

#from modules.embeddings.clap import CLAP_Config, CLAP_Embedding
#embedding = CLAP_Embedding(CLAP_Config())
#embedding.save_pretrained(model_path, subfolder="embedding")

from modules.daes.dae_edm2_q432 import DAE, DAE_Config

#from modules.unets.unet_edm2_p6 import UNetConfig
#unet_cfg = UNetConfig(num_layers_per_block=12, in_channels_emb=0)

#from modules.unets.unet_edm2_q432 import UNetConfig
#unet_cfg = UNetConfig()

#unet_cfg=None
seed = int("f0e772f6a051ff0a", 16)

serial = seed_and_get_module_serial_num(seed)
dae = DAE(DAE_Config(latents_reflect_pad=True,
    latents_img_brightness=1, latents_img_contrast=1, latents_img_saturation=1.8, latents_img_gamma=2))

dae.config.serial_num = serial
print_module_info(dae, "dae")

if input("Save module? (y/n) ").lower() == 'y':
    dae.save_pretrained(model_path, subfolder="dae")
    print(f"Saved model to {model_path}/dae")


from modules.unets.unet_edm2_q432_ddec import UNet, UNetConfig
serial = seed_and_get_module_serial_num(seed)
ddecp = UNet(UNetConfig(x_ref_sigma_scale=0.5, x_ref_noise_mel_density_pow=-0.75/2))
ddecp.config.serial_num = serial
print_module_info(ddecp, "ddecp")

from modules.formats.ms_mdct_dual_10 import MS_MDCT_DualFormat

format: MS_MDCT_DualFormat = MS_MDCT_DualFormat.from_pretrained(model_path, subfolder="format")
mel_density = format.get_mel_density(ddecp.config.in_psd_freqs, ddecp.config.x_ref_noise_mel_density_pow, normalize=True)
x_ref_sigma = (mel_density * ddecp.config.x_ref_sigma_scale).cpu().flatten().tolist()

for i in range(0, len(x_ref_sigma), 10):
    hz = i / len(x_ref_sigma) * format.config.sample_rate / 2
    print(f"{hz} Hz: {x_ref_sigma[i]}")
print("")

if input("Save module? (y/n) ").lower() == 'y':
    ddecp.save_pretrained(model_path, subfolder="ddecp")
    print(f"Saved model to {model_path}/ddecp")


from modules.unets.unet_edm2_p6 import UNet, UNetConfig
unet = UNet(UNetConfig())

#from modules.unets.unet_edm2_q432 import UNet, UNetConfig
#unet = UNet(UNetConfig())

serial = seed_and_get_module_serial_num(seed)
unet.config.serial_num = serial
print_module_info(unet, "unet")

if input("Save module? (y/n) ").lower() == 'y':
    unet.save_pretrained(model_path, subfolder="unet")
    print(f"Saved model to {model_path}/unet")