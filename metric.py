import json
import os
from collections import defaultdict


def read_json(file_path):
    """Read JSON file and return parsed data"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_base_name(image_name):
    """Extract base image name (remove suffix number)"""
    base, ext = os.path.splitext(image_name)
    parts = base.split('_')
    if len(parts) > 1 and parts[-1].isdigit() and len(parts[-1]) == 3:
        base = '_'.join(parts[:-1])
    return base + ext


def group_by_base_name_and_type(data):
    """Group data by base image name and type"""
    groups = defaultdict(lambda: defaultdict(list))
    for item in data:
        base_name = extract_base_name(item['image_name'])
        groups[base_name][item['type']].append(item)
    return groups


def preprocess_data(qa_data, resp_data):
    """Preprocess data and build mapping from (base name, id) to data items"""
    qa_map = {}
    resp_map = {}
    for item in qa_data:
        key = (extract_base_name(item['image_name']), item['id'])
        qa_map[key] = item
    for item in resp_data:
        key = (extract_base_name(item['image_name']), item['id'])
        resp_map[key] = item
    return qa_map, resp_map


def calculate_target_metrics(qa_map, resp_map):
    """Calculate accuracy and CAC for target type"""
    origin_correct, origin_total = 0, 0
    inpainted_correct, inpainted_total = 0, 0

    for key in qa_map:
        if key in resp_map:
            qa_item, resp_item = qa_map[key], resp_map[key]
            if qa_item['type'] == 'target':
                if qa_item['tag'] == 'origin':
                    origin_total += 1
                    if qa_item['answer'] == resp_item['answer']:
                        origin_correct += 1
                elif qa_item['tag'] == 'inpainted':
                    inpainted_total += 1
                    if qa_item['answer'] == resp_item['answer']:
                        inpainted_correct += 1

    o_acc = origin_correct / origin_total if origin_total else 0
    i_acc = inpainted_correct / inpainted_total if inpainted_total else 0
    return {
        'target_origin_accuracy': o_acc,
        'target_inpainted_accuracy': i_acc,
        'cac': o_acc - i_acc
    }


def calculate_absent_metrics(qa_map, resp_map):
    """Calculate accuracy and NAC for absent type"""
    origin_correct, origin_total = 0, 0
    inpainted_correct, inpainted_total = 0, 0

    for key in qa_map:
        if key in resp_map:
            qa_item, resp_item = qa_map[key], resp_map[key]
            if qa_item['type'] == 'absent':
                if qa_item['tag'] == 'origin':
                    origin_total += 1
                    if qa_item['answer'] == resp_item['answer']:
                        origin_correct += 1
                elif qa_item['tag'] == 'inpainted':
                    inpainted_total += 1
                    if qa_item['answer'] == resp_item['answer']:
                        inpainted_correct += 1

    o_acc = origin_correct / origin_total if origin_total else 0
    i_acc = inpainted_correct / inpainted_total if inpainted_total else 0
    return {
        'absent_origin_accuracy': o_acc,
        'absent_inpainted_accuracy': i_acc,
        'nac': i_acc - o_acc
    }


def calculate_overall_accuracy(qa_map, resp_map):
    """Calculate overall accuracy over all matched QA pairs"""
    correct_count, total_count = 0, 0

    for key, qa_item in qa_map.items():
        if key in resp_map:
            total_count += 1
            if qa_item['answer'] == resp_map[key]['answer']:
                correct_count += 1

    return {
        'overall_accuracy': correct_count / total_count if total_count else 0
    }


def calculate_chr(qa_map, resp_map):
    """Calculate error rate CHR for inpaint type"""
    error_count, total_count = 0, 0
    for key in qa_map:
        if key in resp_map:
            qa_item, resp_item = qa_map[key], resp_map[key]
            if qa_item['type'] == 'inpaint':
                total_count += 1
                if qa_item['answer'] != resp_item['answer']:
                    error_count += 1
    return {'chr': error_count / total_count if total_count else 0}


def evaluate(qa_file, resp_file):
    """Main function integrating all metric calculations"""
    try:
        qa_data = read_json(qa_file)
        resp_data = read_json(resp_file)
        qa_map, resp_map = preprocess_data(qa_data, resp_data)

        target_metrics = calculate_target_metrics(qa_map, resp_map)
        absent_metrics = calculate_absent_metrics(qa_map, resp_map)
        overall_metrics = calculate_overall_accuracy(qa_map, resp_map)
        chr_metrics = calculate_chr(qa_map, resp_map)

        return {
            **target_metrics,
            **absent_metrics,
            **overall_metrics,
            **chr_metrics
        }
    except Exception as e:
        print(f"Evaluation error: {str(e)}")
        return {}


if __name__ == "__main__":
    qa_file = "qa.json"
    resp_file = "your_answer.json"
    results = evaluate(qa_file, resp_file)
    print("Evaluation results:")
    for key, value in results.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
