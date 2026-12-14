import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from pathlib import Path
import numpy as np
import random
import pandas as pd


"""
Stand-alone script to generate the dataframe later used for training, testing etc
"""

# Define input directory and output file for the GT descriptor
FIXED_HPARAMS = {
    'input_dir'  : project_root.parent / 'data' / 'IMG_Sequences_dataset' / '99_denoised_mdl105', # ideally with denoised data
    'output_file': project_root/ 'data_loader' / 'df_all_denoised_mdl105.csv',
    'write_csv'  : True,    
}

def generate_GT_descriptor_default(img_paths = None, 
                                   seqs_to_test = ["Seq_01"],
                                   fixed_op = False,
                                   op_num_gt_fixed = 1,
                                   ops2test = ["OP_01"],
                                   op_batch_size = 3):

    rng_gt_generator = random.Random(17)
    if img_paths == None:
        script_dir = Path.cwd()
        img_paths =  script_dir.parent.parent / "noise2noise_NK" / "IMG_Sequences_data" / "02_processed_data"
    seq_paths = sorted([p for p in img_paths.iterdir() if p.is_dir()])    
    
    gt_descriptor = {'image_path': [],
                     'gt_path': [],
                     'seq_num': [],
                     'op_num': [],
                     'batch_num': [],
                     'odd_even': [],
                     'dV_in_[m3/s]': [],
                     'P_1_[Pa]': [],
                     'P_2_[Pa]': [],
                     'T_1_[K]': [],
                     'T_2_[K]': [],
                     'T_cold_[K]': [],
                     'T_hot_[K]': [],
                     'dV_in_[m3/s]_gt': [],
                     'P_1_[Pa]_gt': [],
                     'P_2_[Pa]_gt': [],
                     'T_1_[K]_gt': [],
                     'T_2_[K]_gt': [],
                     'T_cold_[K]_gt': [],
                     'T_hot_[K]_gt': []
                     }
    
    for seq_path in seq_paths:
        
        seq_num = int(seq_path.name.split("_")[1])
        op_path = sorted([p for p in seq_path.iterdir() if p.is_dir() and seq_path.name in seqs_to_test])  

        if fixed_op: # set fixed GT OP
            op_num_gt = op_num_gt_fixed 
            batch_num = 1
            for op in op_path:
                if "OP_" in op.name and op.name in ops2test:
                    op_num = int(op.name.split("_")[1])
                    if op_num == op_num_gt:
                        op_gt = op
                        imgs_gt = sorted([p for p in op_gt.iterdir() if not p.is_dir() and p.suffix == ".tif"])
                        csv_file_gt = sorted([p for p in op_gt.iterdir() if not p.is_dir() and p.suffix == ".csv"])
                        # Read GT metadata
                        if len(csv_file_gt) == 1:
                            df_gt_tmp = pd.read_csv(csv_file_gt[0])
                            # print(csv_file[0].name)
                        else:
                            print(f"csv img mismatch: {len(csv_file_gt)}")
        else:
            op_num_gt = 1 # 1st gt operating point

        for op in op_path:

            if "OP_" in op.name and (op.name in ops2test or not fixed_op):
                op_num = int(op.name.split("_")[1])
                if not fixed_op: # update GT op on the go
                    batch_num = int((op_batch_size+op_num-1)/op_batch_size)
                    if op_num % op_batch_size == 1: # Determine start of new batch (cold,hot,cold)
                        op_num_gt = op_num

                    if op_num == op_num_gt:
                        op_gt = op
                        imgs_gt = sorted([p for p in op_gt.iterdir() if not p.is_dir() and p.suffix == ".tif"])
                        csv_file_gt = sorted([p for p in op_gt.iterdir() if not p.is_dir() and p.suffix == ".csv"])
                        # Read GT metadata
                        if len(csv_file_gt) == 1:
                            df_gt_tmp = pd.read_csv(csv_file_gt[0])
                            # print(csv_file[0].name)
                        else:
                            print(f"csv img mismatch: {len(csv_file_gt)}")
                
                if batch_num != int((op_batch_size+op_num_gt-1)/op_batch_size):
                    print(f"\nBatch mismatch... Seq{seq_num}_OP{op_num}")
                    print(f"batch_current: {batch_num}. Batch GT:{int((op_batch_size+op_num_gt-1)/op_batch_size)}")
                    
                imgs_tmp = sorted([p for p in op.iterdir() if not p.is_dir() and p.suffix == ".tif"])
                csv_file_img = sorted([p for p in op.iterdir() if not p.is_dir() and p.suffix == ".csv"])
                
                # Read csv file from OP directory
                if len(csv_file_img) == 1:
                    df_img_tmp = pd.read_csv(csv_file_img[0])
                    # print(csv_file[0].name)
                else:
                    print(f"csv img mismatch: {len(csv_file_img)}")

                # determine if image is 1st or 2nd of PIV sequence to account for exposure differences
                vec_odd = np.arange(0,len(imgs_tmp),2)
                vec_even = np.arange(1,len(imgs_tmp),2)

                for i, img_i in enumerate(imgs_tmp):
                    str_img_tmp = int(img_i.name.split("img")[1].split(".")[0])
                    if str_img_tmp % 2 == 1:
                        vec_tmp = vec_odd
                        gt_descriptor["odd_even"].append(1)
                    else:
                        vec_tmp = vec_even
                        gt_descriptor["odd_even"].append(2)
                    vec_tmp = np.delete(vec_tmp, np.where(vec_tmp == str_img_tmp-1))
                    img_gt = imgs_gt[rng_gt_generator.choice(vec_tmp)]
                    gt_descriptor["image_path"].append(img_i)
                    gt_descriptor["gt_path"].append(img_gt)
                    gt_descriptor["seq_num"].append(seq_num)
                    gt_descriptor["op_num"].append(op_num)
                    gt_descriptor["batch_num"].append(batch_num)
                    
                    if df_img_tmp['IMG_ID'][i] == img_i.name:
                        gt_descriptor['dV_in_[m3/s]'].append(df_img_tmp['dV_in_[m3/s]'][i])
                        gt_descriptor['P_1_[Pa]'].append(df_img_tmp['P_1_[Pa]'][i])
                        gt_descriptor['P_2_[Pa]'].append(df_img_tmp['P_2_[Pa]'][i])
                        gt_descriptor['T_1_[K]'].append(df_img_tmp['T_1_[K]'][i])
                        gt_descriptor['T_2_[K]'].append(df_img_tmp['T_2_[K]'][i])
                        gt_descriptor['T_cold_[K]'].append(df_img_tmp['T_cold_[K]'][i])
                        gt_descriptor['T_hot_[K]'].append(df_img_tmp['T_hot_[K]'][i])

                        idx_gt_tmp = df_gt_tmp.index[df_gt_tmp['IMG_ID'] == img_gt.name][0]
                        gt_descriptor['dV_in_[m3/s]_gt'].append(df_gt_tmp['dV_in_[m3/s]'][idx_gt_tmp])
                        gt_descriptor['P_1_[Pa]_gt'].append(df_gt_tmp['P_1_[Pa]'][idx_gt_tmp])
                        gt_descriptor['P_2_[Pa]_gt'].append(df_gt_tmp['P_2_[Pa]'][idx_gt_tmp])
                        gt_descriptor['T_1_[K]_gt'].append(df_gt_tmp['T_1_[K]'][idx_gt_tmp])
                        gt_descriptor['T_2_[K]_gt'].append(df_gt_tmp['T_2_[K]'][idx_gt_tmp])
                        gt_descriptor['T_cold_[K]_gt'].append(df_gt_tmp['T_cold_[K]'][idx_gt_tmp])
                        gt_descriptor['T_hot_[K]_gt'].append(df_gt_tmp['T_hot_[K]'][idx_gt_tmp])
                        # print(df_gt_tmp['IMG_ID'][idx_gt_tmp])
                            
                    # print(f"{img_i.name} --> GT: {img_gt.name}")
    return gt_descriptor



if __name__ == '__main__':

    # Define image path
    script_path = Path(__file__).resolve()
    script_dir = script_path.parent
    imgs_path = FIXED_HPARAMS['input_dir']

    write2csv = True

    # Load all sequences relevant for the pipeline and write to pandas dataframe
    gt_descriptor_default = generate_GT_descriptor_default(imgs_path, 
                                                            seqs_to_test = ["Seq_01","Seq_03","Seq_04","Seq_05","Seq_06","Seq_07","Seq_09","Seq_10","Seq_11","Seq_12"],
                                                            fixed_op = False)
    gt_descriptor_Seq02 = generate_GT_descriptor_default(imgs_path,
                                                            op_num_gt_fixed = 1,
                                                            seqs_to_test = ["Seq_02"],
                                                            fixed_op = True,
                                                            ops2test = ["OP_01","OP_02","OP_03","OP_04"])
    gt_descriptor_preheater = generate_GT_descriptor_default(imgs_path,
                                                                op_num_gt_fixed = 6,
                                                                seqs_to_test = ["Seq_08"],
                                                                fixed_op = True,
                                                                ops2test = ["OP_06","OP_08","OP_09","OP_10","OP_11","OP_12","OP_13","OP_14"])


    df_gt_descriptor_default = pd.DataFrame(gt_descriptor_default)
    df_gt_descriptor_Seq02 = pd.DataFrame(gt_descriptor_Seq02)
    df_gt_descriptor_Seq08 = pd.DataFrame(gt_descriptor_preheater)
    df_all = pd.concat([df_gt_descriptor_default,df_gt_descriptor_Seq02,df_gt_descriptor_Seq08],axis=0)
    df_all = df_all.sort_values(by=["seq_num","op_num"], ascending=[True,True]).reset_index(drop=True)


    if FIXED_HPARAMS['write_csv']:
        df_all.to_csv(FIXED_HPARAMS['output_file'], index = False)
        print(f"Write GT descriptor to {FIXED_HPARAMS['output_file']}")
    else:
        print("GT descriptor not written to csv file")
