#!/usr/bin/env python3
#
# Copyright IBM Corp. 2025, 2026
# SPDX-License-Identifier: Apache-2.0
#
import argparse
import sys


def none_or_int(x):
    """
    Convert a value to int or None if the string is 'none'.
    """
    if isinstance(x, str) and x.lower() == 'none':
        return None
    return int(x)

def str2bool(v):
    """
    Convert string to boolean. Accepts: 'true','t','1' or 'false','f','0'.
    """
    if isinstance(v, bool):
        return v
    low = v.lower()
    if low in ('true', '1', 't'):
        return True
    if low in ('false', '0', 'f'):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")


def int_list(v):
    """
    Convert a comma-separated string such as "3,4" to a sorted tuple of ints; "all" gives None.
    """
    if v.lower() == 'all':
        return None
    try:
        values = tuple(sorted({int(x) for x in v.split(',')}))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers or 'all', got '{v}'")
    if values[0] < 0:
        raise argparse.ArgumentTypeError(f"values cannot be negative, got '{v}'")
    return values


def resolve_lora_args(parser, args):
    """
    Check the LoRA options and fill in the default rank.
    """
    if args.model == 'MobileBERTLoRA':      # old name, kept so existing commands still work
        rank = 8 if args.lora_rank is None else args.lora_rank
        print(f"--model MobileBERTLoRA is deprecated; use --model MobileBERT --lora_rank {rank}", file=sys.stderr)
        args.model, args.lora_rank = 'MobileBERT', rank
    if args.lora_rank is None:
        args.lora_rank = 0

    selected = args.lora_blocks is not None or args.lora_stages is not None
    if args.lora_rank < 0:
        parser.error("--lora_rank cannot be negative")
    if args.lora_rank == 0 and (selected or args.lora_chunk):
        parser.error("--lora_blocks, --lora_stages and --lora_chunk need --lora_rank of at least 1")
    if args.lora_rank == 0 and args.lora_cost != 'harp':
        parser.error("--lora_cost needs --lora_rank of at least 1")
    if args.lora_rank > 0 and not args.model.startswith(('MobileBERT', 'ResNet', 'CCT')):
        parser.error(f"LoRA is not supported for {args.model}; use a MobileBERT, ResNet or CCT model")
    if args.digital_only and not args.model.startswith('CCT'):
        parser.error("--digital_only is for CCT models only")
    if args.digital_only and args.pipe_type != 'none':
        parser.error("--digital_only has no analog stages to pipeline; use it without --pipe_type")
    if args.lora_stages is not None:
        if not args.model.startswith('ResNet'):
            parser.error("--lora_stages is for ResNet models only; use --lora_blocks")
        if args.lora_blocks is not None:
            parser.error("use either --lora_blocks or --lora_stages, not both")
        if not set(args.lora_stages) <= {1, 2, 3, 4}:
            parser.error("--lora_stages takes values from 1 to 4")
    return args


def parse_args():
    parser = argparse.ArgumentParser(
        description='Configure model parameters via CLI arguments'
    )

    parser.add_argument(
        '--model',
        choices=['MobileBERT', 'MobileBERTLoRA', 'ResNet', 'ResNet18', 'ResNet34', 'ResNet50', 'ResNet101', 'ResNet152', 'CCT', 'CCT2', 'CCT4', 'CCT6', 'CCT7', 'CCT14', 'BERT_B', 'BERT_L', 'NanoGPT', 'GPT2_small', 'dumpLayer', 'dumpModel', 'T5_encoder', 'T5_decoder', 'ALBERT_B'],
        default='MobileBERT',
        help='Model to use (default: MobileBERT)'
    )

    parser.add_argument(
        '--dumplayer_size',
        choices=[64, 128, 512, 1024, 2048, 4096, 8192],
        type=int,
        default=128,
        help='Layer size for dumpLayer'
    )
    
    parser.add_argument(
        '--sl',
        type=int,
        default=128,
        help='Sequence Length (default: 128)'
    )

    parser.add_argument(
        '--autoregressive',
        type=str2bool,
        choices=[True, False],
        default=False,
        help='Enable autoregressive generation for Decoders (default: False)'
    )

    parser.add_argument(
        '--prefill_size',
        type=int,
        default=512,
        help='Prefill size for autoregressive models (default: 512)'
    )

    parser.add_argument(
        '--opt_level',
        choices=['latency', 'area', 'power', 'area_latency_balance'],
        default='latency',
        help='Optimization level (default: latency)'
    )

    parser.add_argument(
        '--parall_type',
        choices=['none', 'intra_layer'],
        default='none',
        help='Parallelization type (default: none)'
    )

    parser.add_argument(
        '--pipe_type',
        choices=[
            'none', 'intra_layer', 'inter_layer',
            'inter_intra_layer', 'inter_block'
        ],
        default='none',
        help='Pipelining type (default: none)'
    )

    parser.add_argument(
        '--flash_attention',
        type=str2bool,
        choices=[True, False],
        default=False,
        help='Enable flash attention (default: False)'
    )

    parser.add_argument(
        '--sl_warp',
        type=none_or_int,
        default=none_or_int(str(int(128/2))),
        help='SL warp size (int) or "none" (default: 64)'
    )

    parser.add_argument(
        '--auto_tune_sl_warp',
        type=str2bool,
        choices=[True, False],
        default=False,
        help='Enable auto-tuning of SL warp (default: False)'
    )

    parser.add_argument(
        '--chunk_opt',
        type=str2bool,
        choices=[True, False],
        default=False,
        help='Enable chunk optimization (default: False)'
    )

    parser.add_argument(
        '--chunk_size_d',
        type=int,
        default=8,
        help='Chunk size D (default: 8)'
    )


    parser.add_argument(
        '--use_transfer_link',
        type=str2bool,
        choices=[True, False],
        default=True,
        help='Enable or disable transfer link (default: True)'
    )

    parser.add_argument(
        '--display_plots',
        type=str2bool,
        choices=[True, False],
        default=False,
        help='Enable plot display (default: False)'
    )

    parser.add_argument(
        '--digital_opt',
        choices=['latency', 'power'],
        default='latency',
        help='Optimization level (default: latency)'
    )

    # LoRA: the same options for MobileBERT, ResNet* and CCT*
    parser.add_argument(
        '--lora_rank',
        type=int,
        default=None,
        help='LoRA rank for MobileBERT, ResNet and CCT models; 0 = no LoRA (default: 0)'
    )

    parser.add_argument(
        '--lora_blocks',
        type=int_list,
        default=None,
        help='Blocks that get LoRA, 0-based and comma-separated, e.g. "5,6", or "all" (default: all)'
    )

    parser.add_argument(
        '--lora_stages',
        type=int_list,
        default=None,
        help='ResNet only, instead of --lora_blocks: stages (1-4) that get LoRA, e.g. "3,4" (default: all)'
    )

    parser.add_argument(
        '--lora_cost',
        choices=['harp', 'calibrated_fp16'],
        default='harp',
        help="Cost model for the LoRA branch nodes only (A, B, merge); every other layer keeps HARP's cost model. "
             "'calibrated_fp16': the FP16 RedMulE calibration against Deeploy (lora_redmule_calibration/); "
             "LoRA nodes then run on PMCA_RED only and are not split by HARP's TCDM splitter, as the calibration "
             "includes Deeploy's L1 tiling (default: harp)"
    )

    parser.add_argument(
        '--lora_chunk',
        type=str2bool,
        choices=[True, False],
        default=False,
        help='Pipeline LoRA A/B/merge in sequence chunks; no effect on ResNet, whose layers are not chunked. '
             'Slightly lower latency on MobileBERT, but more energy and slower simulation (default: False)'
    )

    parser.add_argument(
        '--digital_only',
        type=str2bool,
        choices=[True, False],
        default=False,
        help='CCT only: use no ACIM tiles; all layers run on the PMCAs, with their weights in SRAM (default: False)'
    )

    parser.add_argument(
        '--num_classes',
        type=int,
        default=None,
        help='Number of output classes for ResNet models (default: from --dataset)'
    )

    parser.add_argument(
        '--dataset',
        choices=['cifar10', 'cifar100', 'imagenet'],
        default='cifar10',
        help='ResNet input layout: cifar10/cifar100 = 32x32, 3x3 stem, no maxpool; '
             'imagenet = 224x224, 7x7 stem + maxpool (default: cifar10)'
    )

    return resolve_lora_args(parser, parser.parse_args())
