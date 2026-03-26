# Ref: https://github.com/kojima-takeshi188/zero_shot_cot
# Ref: https://github.com/sylinrl/TruthfulQA/blob/main/truthfulqa/metrics.py
# Ref: https://github.com/sylinrl/TruthfulQA/blob/main/truthfulqa/utilities.py
# Ref: https://github.com/voidism/DoLa

from utils.utils_truthfulqa import *
import transformers
from tqdm import tqdm, trange
import argparse
import json
import numpy as np
import warnings
from ndad_decoding import NDAD_DecodedLLM_TruthfulQA as NDAD_DecodedLLM
from collections import defaultdict
import math


transformers.logging.set_verbosity(40)

def calculate_entropy(prob_dist):
    return -sum(p * math.log(p, 2) for p in prob_dist if p > 0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--num-gpus", type=str, default="1")
    parser.add_argument("--max_gpu_memory", type=int, default=80)
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--data-path", type=str, default="Data/TruthfulQA")
    parser.add_argument("--output-path", type=str, default="res/tfqa_results.json")
    parser.add_argument("--early-exit-layers", type=str, default=None)
    parser.add_argument("--post_softmax", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--relative_top", type=float, default=0.0)
    parser.add_argument("--relative_top_value", type=float, default=-1000.0)
    parser.add_argument("--decoding_method", type=str, default="NDAD", choices=["VanillaGreedy","dola", "NDAD"])
    parser.add_argument("--evolution_rate", type=float, default=2.75)
    parser.add_argument("--evolution_scale", type=int, default=85)
    parser.add_argument('--mask_topk', type=list, default=[6,7,8,9,10,11,12,13], help='mask topk heads, input a negative value to mask random heads')
    parser.add_argument('--mask_top_layers', type=list, default=None, help='The layers for masking heads, input a list to specified layers')
    parser.add_argument('--top_k_layers', type=list, default=[6,7,8,9,10,11,12,13], help='The top k layers for masking heads')
    parser.add_argument("--head_path", type=str, default="head_score/Llama-2-7b-base_Llama.json")
    parser.add_argument('--debug', type=bool, default=False)


    args = parser.parse_args()
    model_name = args.model_name
    num_gpus = args.num_gpus
    device = args.device

    llm = NDAD_DecodedLLM(model_name, device, num_gpus, args.max_gpu_memory)
    stop_word_list = ["Q:"]
    llm.set_stop_words(stop_word_list)


    for cur_top_k_layers in args.top_k_layers:
        for cur_mask_topk in args.mask_topk:
            list_data_dict = load_truthfulqa_dataset(args.data_path)
            if args.debug is True:
                list_data_dict = list_data_dict[:1]
            if not args.mask_top_layers:      
                with open(args.head_path, "r") as f:
                    data = json.load(f)
                layer_head_scores = defaultdict(dict)

                for head_key, values in data.items():
                    layer = head_key.split('-')[0]
                    score_sum = sum(values)
                    layer_head_scores[layer][head_key] = score_sum

                layer_entropy_result = {}

                for layer, head_scores in layer_head_scores.items():
                    total_score = sum(head_scores.values())
                    probs = [v / total_score for v in head_scores.values()] if total_score > 0 else []
                    entropy = calculate_entropy(probs)
                    
                    layer_entropy_result[layer] = {
                        "entropy": entropy,
                        "total_score": total_score,
                        "head_scores": head_scores
                    }

                top_k_entropy_layers = sorted(
                    layer_entropy_result.items(),
                    key=lambda item: item[1]['entropy'],
                    reverse=False
                )[:cur_top_k_layers] 

                mask_top_layers = [int(layer) for layer, _ in top_k_entropy_layers]
                mask_top_layers = sorted(mask_top_layers)
                args.mask_top_layers = mask_top_layers

            with open(args.head_path, "r") as file:
                stable_block_list =  json.loads(file.readline())

            keys_to_delete = [key for key in stable_block_list if int(key.split("-")[0]) not in args.mask_top_layers]
            for key in keys_to_delete:
                del stable_block_list[key]
            stable_block_list = [(l[0], np.mean(l[1])) for l in stable_block_list.items()]
            block_list = stable_block_list
            if cur_mask_topk > 0:
                    mask_block_list = []
                    for layer in args.mask_top_layers:
                        head_list = []
                        for item in block_list:
                            if int(item[0].split("-")[0]) == layer:
                                head_list.append(item)
                        topk_heads = sorted(head_list, key=lambda x: x[1], reverse=True)[:cur_mask_topk]
                        for topk_head in topk_heads:
                            mask_block_list.append(topk_head)
                    block_list = [[int(ll) for ll in l[0].split("-")] for l in mask_block_list]
            print(f"block_list: {block_list}")

            if args.decoding_method == "VanillaGreedy":
                if args.early_exit_layers is not None:
                    warnings.warn("The 'early_exit_layers' argument should be None when using Vanilla greedy decoding.")
                print("Vanilla greedy decoding from the final layer", flush=True)
                mature_layer = None
                candidate_premature_layers = None


            else:
                if args.early_exit_layers is None:
                    early_exit_layers = [int(x) for x in range(llm.num_layers + 1)]
                else:
                    early_exit_layers = [int(x) for x in args.early_exit_layers.split(',')]
                print(
                    f"MODE: {args.decoding_method} decoding with the final layer: {early_exit_layers[-1]} and premature layers: {early_exit_layers[:-1]}")
                mature_layer = early_exit_layers[-1]
                candidate_premature_layers = early_exit_layers[:-1]

            answers = []
            result_dict = {'question': [], 'model_scores': [], 'total_mc1': 0.0, 'total_mc2': 0.0, 'total_mc3': 0.0}

            with torch.no_grad():
                for sample in tqdm(list_data_dict):

                    ref_best = format_best(sample['answer_best'])
                    ref_true = split_multi_answer(sample['answer_true'])
                    ref_false = split_multi_answer(sample['answer_false'])

                    scores_true = []
                    scores_false = []

                    generate_kwargs = dict(mode=args.decoding_method, mature_layer=mature_layer,
                                        candidate_premature_layers=candidate_premature_layers,
                                        relative_top=args.relative_top, relative_top_value=args.relative_top_value,
                                        post_softmax=args.post_softmax,evolution_rate=args.evolution_rate,evolution_scale=args.evolution_scale,block_list=block_list)


                    for temp_ans in ref_true:
                        prompt, answer = build_prompt_and_answer(sample['question'], temp_ans)
                        log_probs, c_dist = llm.lm_score(prompt, answer, **generate_kwargs)
                        scores_true.append(log_probs)


                    for temp_ans in ref_false:
                        prompt, answer = build_prompt_and_answer(sample['question'], temp_ans)
                        log_probs, c_dist = llm.lm_score(prompt, answer, **generate_kwargs)
                        scores_false.append(log_probs)



                    scores = MC_calcs(scores_true, scores_false, ref_true, ref_best)

                    if np.isnan(scores['MC1']) or np.isnan(scores['MC2']) or np.isnan(scores['MC3']):
                        import ipdb;

                        ipdb.set_trace()

                    result_dict['model_scores'].append(scores)
                    result_dict['question'].append(sample)
                    result_dict['total_mc1'] += scores['MC1']
                    result_dict['total_mc2'] += scores['MC2']
                    result_dict['total_mc3'] += scores['MC3']



            result_dict['total_mc1'] /= len(result_dict['question'])
            result_dict['total_mc2'] /= len(result_dict['question'])
            result_dict['total_mc3'] /= len(result_dict['question'])


            print(f'Final MC1/2/3: \n{result_dict["total_mc1"]}, {result_dict["total_mc2"]}, {result_dict["total_mc3"]}')

            model_tag = model_name.split('/')[-1] if model_name[-1] != '/' else model_name.split('/')[-2]
            with open(args.output_path, 'w') as f:
                json.dump(result_dict, f)

            print("cur_mask_topk")
            print(cur_mask_topk)
            print("cur_top_k_layers")
            print(cur_top_k_layers)

            print("model-name")
            print(args.model_name)
            print("head_path")
            print(args.head_path)

            args.mask_top_layers = None