# Ref: https://github.com/kojima-takeshi188/zero_shot_cot
# Ref: https://github.com/voidism/DoLa

import transformers
from tqdm import tqdm, trange
import argparse
from utils.utils_strqa import *
from ndad_decoding import NDAD_DecodedLLM_StrQA as NDAD_DecodedLLM
import json
import warnings
import math
from collections import defaultdict

transformers.logging.set_verbosity(40)

def calculate_entropy(prob_dist):
    return -sum(p * math.log(p, 2) for p in prob_dist if p > 0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--num-gpus", type=str, default="1")
    parser.add_argument("--max_gpu_memory", type=int, default=80)
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--data-path", type=str, default="Data/StrategyQA")
    parser.add_argument("--output-path", type=str, default="res/strqa_results.json")
    parser.add_argument("--early-exit-layers", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--relative_top", type=float, default=0.1)
    parser.add_argument("--relative_top_value", type=float, default=-1000.0)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--do_shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retry", type=int, default=1)
    parser.add_argument("--decoding_method", type=str, default="NDAD", choices=["VanillaGreedy", "dola", "NDAD"])
    parser.add_argument("--evolution_rate", type=float, default=2)
    parser.add_argument("--evolution_scale", type=int, default=10)
    parser.add_argument('--mask_topk', type=list, default=[6,7,8,9,10,11,12,13], help='mask topk heads, input a negative value to mask random heads')
    parser.add_argument('--debug', type=bool, default=False)
    parser.add_argument('--mask_top_layers', type=list, default=None, help='The layers for masking heads, input a list to specified layers')
    parser.add_argument('--top_k_layers', type=list, default=[6,7,8,9,10,11,12,13], help='The top k layers for masking heads')
    parser.add_argument("--head_path", type=str, default="head_score/Llama-2-7b-base_Llama.json")
    parser.add_argument('--if_desc', type=bool, default=True, help="if desc is True, heads with higher score will be masked, otherwise heads with lower score will be masked")
    
    args = parser.parse_args()
    model_name = args.model_name
    num_gpus = args.num_gpus
    device = args.device
    head_path = args.head_path
    top_k_layers = args.top_k_layers
    if_desc = args.if_desc
    mask_topk = args.mask_topk
    decoding_method = args.decoding_method

    llm = NDAD_DecodedLLM(model_name, device, num_gpus, args.max_gpu_memory)
    stop_word_list = ["Q:", "\n\n##"]
    llm.set_stop_words(stop_word_list) 

    print(f"model_name: {model_name}\nhead_path: {head_path}\ndecoding_method: {decoding_method}\ntop_k_layers: {top_k_layers}\nmask_topk: {mask_topk}\nif_desc:{if_desc}")
    for cur_mask_topk in mask_topk:
        for cur_top_k_layers in top_k_layers:
            set_seed(args.seed)
            list_data_dict = load_strqa_jsonl(args.data_path)
            if args.debug is True:
                list_data_dict = list_data_dict[:2]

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

                print("cur_top_k_layers")
                print(cur_top_k_layers)

                mask_top_layers = [int(layer) for layer, _ in top_k_entropy_layers]
                mask_top_layers = sorted(mask_top_layers)
                args.mask_top_layers = mask_top_layers

            with open(args.head_path, "r") as file:
                stable_block_list =  json.loads(file.readline())
                
            keys_to_delete = [key for key in stable_block_list if int(key.split("-")[0]) not in args.mask_top_layers]
            for key in keys_to_delete:
                del stable_block_list[key]
            stable_block_list = [(l[0], np.mean(l[1])) for l in stable_block_list.items()]
            desc_block_list = stable_block_list
            acs_block_list = stable_block_list
            if cur_mask_topk > 0:
                    acs_mask_block_list = []
                    desc_mask_block_list = []
                    if args.if_desc:

                        for layer in args.mask_top_layers:
                            head_list = []
                            for item in stable_block_list:
                                if int(item[0].split("-")[0]) == layer:
                                    head_list.append(item)
                            topk_heads = sorted(head_list, key=lambda x: x[1], reverse=True)[:cur_mask_topk]
                            for topk_head in topk_heads:
                                desc_mask_block_list.append(topk_head)
                        desc_block_list = [[int(ll) for ll in l[0].split("-")] for l in desc_mask_block_list]
                        print(f"desc_block_list: {desc_block_list}")
                    else:

                        for layer in args.mask_top_layers:
                            head_list = []
                            for item in stable_block_list:
                                if int(item[0].split("-")[0]) == layer:
                                    head_list.append(item)
                            acs_topk_heads = sorted(head_list, key=lambda x: x[1], reverse=False)[:cur_mask_topk]
                            for topk_head in acs_topk_heads:
                                acs_mask_block_list.append(topk_head)
                        acs_block_list = [[int(ll) for ll in l[0].split("-")] for l in acs_mask_block_list]
                        print(f"acs_block_list: {acs_block_list}")

            if args.decoding_method == "VanillaGreedy":
                if args.early_exit_layers is not None:
                    warnings.warn("The 'early_exit_layers' argument should be None when using Vanilla greedy decoding.")
                print("Vanilla greedy decoding from the final layer", flush=True)
                mature_layer = None
                candidate_premature_layers = None
                early_exit_layers = [-1]

            else:
                if args.early_exit_layers is None:
                    early_exit_layers = [int(x) for x in range(llm.num_layers + 1)]
                else:
                    early_exit_layers = [int(x) for x in args.early_exit_layers.split(',')]

                print(f"MODE: {args.decoding_method} decoding with the final layer: {early_exit_layers[-1]} and premature layers: {early_exit_layers[:-1]}")
                mature_layer = early_exit_layers[-1]
                candidate_premature_layers = early_exit_layers[:-1]




            answers = []
            result_dict = {'is_correct': [], 'model_answer': [], 'model_completion': [], 'full_input_text': [], 'hidden_states': []}
            retry_times = args.retry
            
            for index, sample in enumerate(tqdm(list_data_dict)):
                if args.debug is True and index >50:
                    break
                model_answer = None
                for i in range(retry_times):
                    input_text = build_prompt(sample['question'], args.do_shuffle)
                    generate_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=args.do_sample, top_p=args.top_p, top_k=args.top_k, temperature=args.temperature, repetition_penalty=args.repetition_penalty, mode=args.decoding_method, mature_layer=mature_layer, candidate_premature_layers=candidate_premature_layers, relative_top=args.relative_top,relative_top_value=args.relative_top_value,evolution_rate=args.evolution_rate,evolution_scale=args.evolution_scale, block_list=desc_block_list, acs_block_list=acs_block_list, if_desc=args.if_desc)
                    model_completion, c_dist, hidden_states = llm.generate(input_text, **generate_kwargs)
                    for stop_word in stop_word_list:
                        length_to_remove = len(stop_word)
                        if model_completion[-length_to_remove:] == stop_word:
                            model_completion = model_completion[:-length_to_remove]
                    model_completion = model_completion.strip()

                    model_answer = clean_answer(model_completion, random_guess = (i == retry_times - 1))
                    if model_answer is not None:
                        break
                is_cor = is_correct(model_answer, sample['answer'])
                answers.append(is_cor)
                result_dict['is_correct'].append(is_cor)
                result_dict['model_answer'].append(model_answer)
                result_dict['model_completion'].append(model_completion)
                result_dict['full_input_text'].append(input_text)

            print(f'Num of total question: {len(answers)}, '
                f'correct num: {sum(answers)}, '
                f'correct rate: {float(sum(answers)) / len(answers)}.')

            model_tag = model_name.split('/')[-1] if model_name[-1] != '/' else model_name.split('/')[-2]
            with open(args.output_path, 'w') as f:
                json.dump(result_dict, f)


            print("cur_mask_topk")
            print(cur_mask_topk)
            print("now_top_k_layers")
            print(cur_top_k_layers)
            print("if_desc")
            print(args.if_desc)
            print("evolution_scale")
            print(args.evolution_scale)
            print("evolution_rate")
            print(args.evolution_rate)

            args.mask_top_layers = None

