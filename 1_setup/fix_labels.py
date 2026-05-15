import nibabel as nib
import numpy as np
import glob

labels_dir = "/home/benjamin/Year_4_Delivery/Semester2/deep-learning/AI/nnunet_data/nnUNet_raw/Dataset001_BraTS2020/labelsTr"

for path in glob.glob(f"{labels_dir}/*.nii.gz"):
    img = nib.load(path)
    data = np.rint(img.get_fdata()).astype(np.int32)
    
    if 4 in np.unique(data):
        data[data == 4] = 3
        nib.save(nib.Nifti1Image(data, img.affine, img.header), path)
        print(f"Fixed: {path}")
    else:
        print(f"OK:    {path}")

print("Done.")