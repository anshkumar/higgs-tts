import os
import argparse
import numpy as np
import torch
import torchaudio
from datasets import Dataset, Features, Sequence, Value
from transformers import AutoTokenizer
import json
from pathlib import Path
import locale
import sys

# Add parent directory to path to import higgs modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_processing.higgs_audio_tokenizer import load_higgs_audio_tokenizer

# Set locale for UTF-8 support
locale.getpreferredencoding = lambda: "UTF-8"

# Base configuration
OUTPUT_DIR = "combined_tts_dataset_higgs"

# Token constants (same as LongCat for LLM compatibility)
TOKENISER_LENGTH = 128256
START_OF_TEXT = 128000
END_OF_TEXT = 128009
START_OF_SPEECH = TOKENISER_LENGTH + 1  # 128257
END_OF_SPEECH = TOKENISER_LENGTH + 2    # 128258
START_OF_HUMAN = TOKENISER_LENGTH + 3    # 128259
END_OF_HUMAN = TOKENISER_LENGTH + 4     # 128260
START_OF_AI = TOKENISER_LENGTH + 5       # 128261
END_OF_AI = TOKENISER_LENGTH + 6         # 128262
PAD_TOKEN = TOKENISER_LENGTH + 7         # 128263
AUDIO_TOKENS_START = TOKENISER_LENGTH + 10  # 128266

# Higgs token configuration
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Higgs uses RVQ with 8 codebooks, each of size 1024
#
# For LLM training, add these tokens:
# number_add_tokens = 8192 (8 × 1024) + 10 (special)
# new_tokens = [f"<custom_token_{i}>" for i in range(0, number_add_tokens + 1)]
# tokenizer.add_tokens(new_tokens)
# model.resize_token_embeddings(len(tokenizer))
#
# Token ID ranges:
#   128257-128266: Special tokens (10)
#   128266-129289: Codebook 0 (1024)
#   129290-130313: Codebook 1 (1024)  
#   130314-131337: Codebook 2 (1024)
#   131338-132361: Codebook 3 (1024)
#   132362-133385: Codebook 4 (1024)
#   133386-134409: Codebook 5 (1024)
#   134410-135433: Codebook 6 (1024)
#   135434-136457: Codebook 7 (1024)
#
# Total: 8,202 new tokens
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CODEBOOK_SIZE = 1024
NUM_CODEBOOKS = 8


def load_audio_with_higgs(
    audio_path: str,
    higgs_model,
    normalize: bool = False
) -> list:
    """
    Load and tokenize audio using Higgs codec.
    
    Args:
        audio_path: Path to audio file
        higgs_model: Higgs tokenizer instance
        normalize: Whether to normalize audio
        
    Returns:
        List of Higgs audio tokens in interleaved format
    """
    try:
        # Load audio
        if normalize:
            try:
                from pydub import AudioSegment
                import tempfile
                audio_segment = AudioSegment.from_file(audio_path)
                normalized_audio = audio_segment.normalize()
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                    normalized_audio.export(temp_file.name, format="wav")
                    waveform, sample_rate = torchaudio.load(temp_file.name)
                    os.unlink(temp_file.name)
            except Exception as e:
                print(f"Warning: Failed to normalize {audio_path}, using original: {e}")
                waveform, sample_rate = torchaudio.load(audio_path)
        else:
            waveform, sample_rate = torchaudio.load(audio_path)
        
        # Convert to mono if needed
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Encode with Higgs (returns codes of shape [num_codebooks, num_frames])
        codes = higgs_model.encode(audio_path, sr=sample_rate, loudness_normalize=normalize)
        
        # Interleave codes
        # Higgs format: [cb0, cb1, cb2, ..., cb7] per frame
        all_codes = []
        
        codes_np = codes.cpu().numpy() if torch.is_tensor(codes) else codes
        num_codebooks, num_frames = codes_np.shape
        
        for i in range(num_frames):
            # All codebook tokens for this frame
            for q in range(num_codebooks):
                offset = AUDIO_TOKENS_START + (q * CODEBOOK_SIZE)
                all_codes.append(int(codes_np[q, i]) + offset)
        
        return all_codes
        
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        import traceback
        traceback.print_exc()
        return None


def process_entry(
    file_id: str,
    text: str,
    audio_path: str,
    speaker_name: str,
    higgs_model,
    tokenizer,
    normalize: bool = False,
    language: str = None
):
    """
    Process a single audio-text pair with Higgs.
    
    Args:
        file_id: Unique identifier
        text: Text transcription
        audio_path: Path to audio file
        speaker_name: Speaker identifier
        higgs_model: Higgs tokenizer instance
        tokenizer: Text tokenizer
        normalize: Whether to normalize audio
        language: Language name (optional)
    """
    try:
        # Tokenize audio with Higgs
        audio_codes = load_audio_with_higgs(audio_path, higgs_model, normalize)
        
        if not audio_codes:
            return None
        
        # Format text with language and speaker
        if language:
            text_prompt = f"{language} {speaker_name}: {text}"
        else:
            text_prompt = f"{speaker_name}: {text}"
        
        # Tokenize text
        text_ids = tokenizer.encode(text_prompt, add_special_tokens=True)
        text_ids.append(END_OF_TEXT)
        
        # Create full input tokens
        input_ids = (
            [START_OF_HUMAN]
            + text_ids
            + [END_OF_HUMAN]
            + [START_OF_AI]
            + [START_OF_SPEECH]
            + audio_codes
            + [END_OF_SPEECH]
            + [END_OF_AI]
        )
        
        # Create attention mask
        attention_mask = [1] * len(input_ids)
        
        return {
            "file_id": file_id,
            "source": speaker_name,
            "input_ids": input_ids,
            "labels": input_ids,
            "attention_mask": attention_mask,
            "original_text": text,
            "audio_path": audio_path
        }
        
    except Exception as e:
        print(f"Error processing entry {file_id}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Create TTS dataset using Higgs Audio Codec",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default=OUTPUT_DIR,
        help='Directory to save the dataset'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='datasets_config.yaml',
        help='Path to dataset configuration YAML file'
    )
    parser.add_argument(
        '--higgs_model',
        type=str,
        default='bosonai/higgs-audio-v2-tokenizer',
        help='Higgs model path or HuggingFace repo'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device (cuda or cpu)'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("Higgs Dataset Creation")
    print("="*70)
    print(f"Output directory: {args.output_dir}")
    print(f"Higgs model: {args.higgs_model}")
    print(f"Device: {args.device}")
    print("="*70)
    
    # Initialize tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")

    # Add custom tokens (same as in train.py)
    NUM_SPECIAL_TOKENS = 10
    
    total_audio_tokens = NUM_CODEBOOKS * CODEBOOK_SIZE
    number_add_tokens = NUM_SPECIAL_TOKENS + total_audio_tokens
    
    new_tokens = [f"<custom_token_{i}>" for i in range(0, number_add_tokens + 1)]
    num_added = tokenizer.add_tokens(new_tokens)
    print(f"✓ Added {num_added} custom tokens to tokenizer")
    print(f"✓ Total tokenizer vocabulary size: {len(tokenizer):,}")
    print(f"  Token breakdown:")
    print(f"    - Codebooks:  {NUM_CODEBOOKS} × {CODEBOOK_SIZE:,} = {total_audio_tokens:,} tokens")
    print(f"    - Special:    {NUM_SPECIAL_TOKENS} tokens")
    print(f"    - Total new:  {number_add_tokens:,} tokens")

    # Initialize Higgs encoder
    print("\nInitializing Higgs encoder...")
    higgs_model = load_higgs_audio_tokenizer(args.higgs_model, device=args.device)
    print(f"✓ Higgs model loaded")
    print(f"  Sample rate: {higgs_model.sampling_rate} Hz")
    print(f"  Frame rate: {higgs_model.tps} fps")
    print(f"  Num codebooks: {higgs_model.num_codebooks}")
    
    # Load dataset configuration
    import yaml
    print(f"\nLoading dataset configuration from: {args.config}")
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    dataset_configs = config.get('datasets', [])
    print(f"Found {len(dataset_configs)} dataset configurations")
    
    # Process all datasets
    all_entries = []
    
    for i, ds_config in enumerate(dataset_configs):
        dataset_path = ds_config.get('dataset_path')
        speaker_name = ds_config.get('speaker_name')
        num_samples = ds_config.get('num_samples')
        normalize = ds_config.get('normalize', False)
        language = ds_config.get('language')
        
        print(f"\n{'='*70}")
        print(f"Processing dataset {i+1}/{len(dataset_configs)}: {speaker_name}")
        print(f"{'='*70}")
        
        if not os.path.exists(dataset_path):
            print(f"Warning: Dataset path does not exist: {dataset_path}")
            continue
        
        # Load dataset (CSV or JSONL)
        if dataset_path.endswith('.csv'):
            import pandas as pd
            df = pd.read_csv(dataset_path, on_bad_lines='skip', engine='python')
            
            # Standardize columns
            if 'transcription' in df.columns:
                df['text'] = df['transcription']
            if 'audio' in df.columns:
                df['audio_path'] = df['audio']
            if 'audio_file' in df.columns:
                df['audio_path'] = df['audio_file']
            
            # Sample if needed
            if num_samples and num_samples < len(df):
                df = df.sample(n=num_samples, random_state=42)
            
            print(f"Processing {len(df)} samples...")
            
            if speaker_name == "" or speaker_name is None:
                override_speaker_name = True
            else:
                override_speaker_name = False
            
            for idx, row in df.iterrows():
                if idx % 100 == 0:
                    print(f"  Progress: {idx}/{len(df)}")
                
                # Override speaker name if needed (for multi-speaker datasets)
                if override_speaker_name:
                    current_speaker_name = row.get('speaker_name', f'speaker_{idx}')
                else:
                    current_speaker_name = speaker_name
                
                entry = process_entry(
                    file_id=row.get('file_id', f'entry_{idx}'),
                    text=row['text'],
                    audio_path=row['audio_path'],
                    speaker_name=current_speaker_name,
                    higgs_model=higgs_model,
                    tokenizer=tokenizer,
                    normalize=normalize,
                    language=language
                )
                
                if entry:
                    all_entries.append(entry)
        
        elif dataset_path.endswith('.json') or dataset_path.endswith('.jsonl'):
            # Read JSONL file line by line
            entries = []
            with open(dataset_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        entry = json.loads(line.strip())
                        entries.append(entry)
                    except json.JSONDecodeError as e:
                        print(f"Error parsing JSON line: {e}")
                        continue
            
            # Apply sampling if specified
            if num_samples is not None:
                import random
                random.seed(42)
                entries = random.sample(entries, min(num_samples, len(entries)))
            
            print(f"Processing {len(entries)} samples...")
            
            # Check if speaker name should be overridden from manifest
            if speaker_name == "" or speaker_name is None:
                override_speaker_name = True
            else:
                override_speaker_name = False
            
            # Process each entry
            for idx, entry_data in enumerate(entries):
                if idx % 100 == 0:
                    print(f"  Progress: {idx}/{len(entries)}")
                
                # Extract data
                if 'audio_filepath' not in entry_data or 'text' not in entry_data:
                    print(f"Skipping entry {idx}: Missing required fields")
                    continue
                
                text = entry_data['text']
                audio_path = entry_data['audio_filepath']
                
                # Override speaker name if needed (for multi-speaker datasets)
                if override_speaker_name:
                    current_speaker_name = entry_data.get('speaker', f'speaker_{idx}')
                else:
                    current_speaker_name = speaker_name
                
                # Create a file ID
                file_id = f"entry_{idx}"
                
                # Process the entry
                processed_entry = process_entry(
                    file_id=file_id,
                    text=text,
                    audio_path=audio_path,
                    speaker_name=current_speaker_name,
                    higgs_model=higgs_model,
                    tokenizer=tokenizer,
                    normalize=normalize,
                    language=language
                )
                
                if processed_entry:
                    all_entries.append(processed_entry)
        
        else:
            print(f"Warning: Unsupported file format: {dataset_path}")
            continue
    
    # Create dataset
    print(f"\n{'='*70}")
    print(f"Creating final dataset...")
    print(f"Total entries: {len(all_entries)}")
    print(f"{'='*70}")
    
    # Extract speakers
    speakers = list(set(entry["source"] for entry in all_entries))
    
    # Define features
    features = Features({
        'input_ids': Sequence(Value('int64')),
        'labels': Sequence(Value('int64')),
        'attention_mask': Sequence(Value('int64'))
    })
    
    # Keep only required columns
    minimal_entries = []
    for entry in all_entries:
        minimal_entries.append({
            'input_ids': entry['input_ids'],
            'labels': entry['labels'],
            'attention_mask': entry['attention_mask']
        })
    
    combined_dataset = Dataset.from_list(minimal_entries, features=features)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save metadata
    metadata = {
        "codec": "Higgs",
        "num_codebooks": NUM_CODEBOOKS,
        "codebook_size": CODEBOOK_SIZE,
        "speakers": speakers,
        "total_examples": len(all_entries),
        "examples_by_speaker": {
            speaker: sum(1 for entry in all_entries if entry["source"] == speaker)
            for speaker in speakers
        }
    }
    
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    # Save dataset
    combined_dataset.save_to_disk(args.output_dir)
    
    print(f"\n{'='*70}")
    print("DATASET CREATION COMPLETE")
    print(f"{'='*70}")
    print(f"Dataset saved to: {args.output_dir}")
    print(f"Total examples: {len(combined_dataset)}")
    print(f"Speakers: {', '.join(speakers)}")
    print(f"\n✓ Ready for training!")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()

