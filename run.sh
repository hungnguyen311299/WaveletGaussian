#!/usr/bin/env bash
# Run one method on every benchmark scene (4 input views) and print the mean test metrics.
#   bash run.sh <gaussianobject|waveletgaussian> [mip360|omni3d]      (default: both datasets)
# Per scene: visual hull -> coarse 3DGS -> corrupted renders (leave-one-out, or online random
# masking for waveletgaussian) -> LoRA fine-tuning (waveletgaussian: LL diffusion + HF refiner + IDWT; inpainting
# ControlNet on Mip-NeRF 360, tile ControlNet on OmniObject3D) -> 3DGS repair
# (-> opacity rule + wavelet-shrinkage distillation, waveletgaussian) -> test-view evaluation.
# Outputs go to output/<dataset>/<scene>/. Finished stages are skipped, so the script can be re-run.
set -euo pipefail
cd "$(dirname "$0")"
METHOD=${1:?usage: bash run.sh <gaussianobject|waveletgaussian> [mip360|omni3d]}
DATASETS=${2:-mip360 omni3d}
MIP360=${MIP360:-bonsai garden kitchen}
OMNI3D=${OMNI3D:-backpack_016 box_043 broccoli_003 corn_007 dinosaur_006 flower_pot_007 gloves_009_1080 \
guitar_002 hamburger_012 picnic_basket_009 pineapple_013 sandwich_003 suitcase_006 timer_010_1080 \
toy_plane_005 toy_truck_037 vase_012}
export PYTHONPATH=$PWD:$PWD/submodules/minLoRA:$PWD/submodules/CLIP:${PYTHONPATH:-}
GS="--sparse_view_num 4 --sh_degree 2 --init_pcd_name visual_hull_4 --white_background"
run() { echo "[$(date +%T)] $*"; "$@"; }

AVG="system.controlnet_num_samples=4 system.var_weighting=true"  # 4 averaged, agreement-weighted samples
case $METHOD in
    gaussianobject)   CORRUPT=loo; LORA=lora_rgb; LORA_ARGS=""; REPAIR_ARGS="" ;;
    waveletgaussian)  CORRUPT=orm; LORA=lora_wg; LORA_ARGS="--wavelet"; REPAIR_ARGS="system.wavelet=true $AVG" ;;
    *) echo "unknown method: $METHOD"; exit 1 ;;
esac

run_scene() {  # run_scene <dataset> <scene>
    local DATASET=$1 SCENE=$2 RES HULL
    local D=data/$1/$2 O=output/$1/$2 M=output/$1/$2/$METHOD
    local LORA_ARGS="$LORA_ARGS" REPAIR_ARGS="$REPAIR_ARGS"
    if [[ $METHOD == waveletgaussian && $DATASET == mip360 ]]; then  # inpainting ControlNet on Mip-NeRF 360
        LORA_ARGS+=" --inpaint"; REPAIR_ARGS+=" system.inpaint=true"
    fi
    case $DATASET in
        mip360) RES=4; HULL="--reso 2" ;;
        omni3d) RES=2; HULL="--reso 1" ;;
    esac
    # the default carving cube (+-4 around the camera centre) cuts off these objects
    case $SCENE in
        guitar_002)    HULL+=" --cube_size_shift_x 0.19 --cube_size_shift_y 3.19 --cube_size_shift_z 4.37" ;;
        suitcase_006)  HULL+=" --cube_size_shift_x 0.72 --cube_size_shift_y 2.4 --cube_size_shift_z 5.19" ;;
        toy_truck_037) HULL+=" --cube_size_shift_x 0.15 --cube_size_shift_y 2.84 --cube_size_shift_z 3.43" ;;
    esac

    [[ -f $D/visual_hull_4.ply ]] || run python visual_hull.py --sparse_id 4 --data_dir $D $HULL --not_vis

    [[ -f $O/coarse/point_cloud/iteration_10000/point_cloud.ply ]] ||
        run python train_gs.py -s $D -m $O/coarse -r $RES $GS --random_background

    local ready=1 i
    for i in $(cat $D/sparse_4.txt); do [[ -f $O/$CORRUPT/leave_$i/diffs.pkl ]] || ready=0; done
    if [[ $ready == 0 && $CORRUPT == loo ]]; then
        run python leave_one_out_stage1.py -s $D -m $O/loo -r $RES $GS --random_background
        run python leave_one_out_stage2.py -s $D -m $O/loo -r $RES $GS --random_background
    elif [[ $ready == 0 ]]; then
        run python orm.py -s $D -m $O/orm -r $RES $GS --random_background
    fi

    [[ -f $O/$LORA/ckpts-lora/lora-step=1799.ckpt ]] ||
        run python train_lora.py --exp_name $DATASET/$SCENE/$LORA --prompt xxy5syt00 --sh_degree 2 \
            --resolution $RES --sparse_num 4 --data_dir $D --gs_dir $O/coarse --loo_dir $O/$CORRUPT \
            --bg_white --sd_locked --train_lora --use_prompt_list \
            --add_diffusion_lora --add_control_lora --add_clip_lora $LORA_ARGS

    [[ -f $M/repair/save/last.ply ]] ||
        run python train_repair.py --config configs/gaussian-object.yaml --train --gpu 0 \
            exp_root_dir=$O name=$METHOD tag=repair \
            system.init_dreamer=$O/coarse system.exp_name=$O/$LORA system.sh_degree=2 system.refresh_size=8 \
            data.data_dir=$D data.resolution=$RES data.sparse_num=4 data.refresh_size=8 \
            data.prompt="a photo of a xxy5syt00" $REPAIR_ARGS

    local PLY=$M/repair/save/last.ply
    if [[ $METHOD != gaussianobject ]]; then
        PLY=$M/final.ply
        [[ -f $PLY ]] || run python shrink_distill.py -m $O/coarse --load_ply $M/repair/save/last.ply --out_ply $PLY $GS
    fi

    [[ -f $M/eval/test/ours_None/results.json ]] ||
        run python render.py -m $O/coarse $GS --skip_all --skip_train -ng --load_ply $PLY --results_folder $M/eval
}

for DATASET in $DATASETS; do
    case $DATASET in
        mip360) SCENES=$MIP360 ;;
        omni3d) SCENES=$OMNI3D ;;
        *) echo "unknown dataset: $DATASET"; exit 1 ;;
    esac
    for SCENE in $SCENES; do run_scene $DATASET $SCENE; done
    python - $METHOD $DATASET $SCENES <<'EOF'
import json, sys
method, dataset, scenes = sys.argv[1], sys.argv[2], sys.argv[3:]
r = [json.load(open(f"output/{dataset}/{s}/{method}/eval/test/ours_None/results.json")) for s in scenes]
mean = {k: sum(x[k] for x in r) / len(r) for k in ("PSNR", "SSIM", "LPIPS")}
print(f"{method} on {dataset} ({len(r)} scenes): PSNR {mean['PSNR']:.2f} / SSIM {mean['SSIM']:.4f} / LPIPS {mean['LPIPS']:.4f}")
EOF
done
