"""
Autonomous mode for PageIndex.

Watches a directory for new PDF/Markdown files and processes them automatically,
or batch-processes all files in a directory.

Usage:
    # Watch a directory for new files (runs continuously):
    python3 run_autonomous.py --watch /path/to/docs/

    # Batch process all files in a directory:
    python3 run_autonomous.py --batch /path/to/docs/

    # Watch with custom poll interval and output directory:
    python3 run_autonomous.py --watch /path/to/docs/ --output ./results --interval 30

    # Process only PDFs or only Markdown files:
    python3 run_autonomous.py --watch /path/to/docs/ --file-type pdf
"""

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

from pageindex import page_index_main, config
from pageindex.page_index_md import md_to_tree
from pageindex.utils import ConfigLoader


SUPPORTED_PDF_EXTENSIONS = {'.pdf'}
SUPPORTED_MD_EXTENSIONS = {'.md', '.markdown'}


def find_files(directory, file_type='all'):
    """Find all supported files in a directory."""
    files = []
    for entry in os.scandir(directory):
        if not entry.is_file():
            continue
        ext = os.path.splitext(entry.name)[1].lower()
        if file_type == 'pdf' and ext in SUPPORTED_PDF_EXTENSIONS:
            files.append(entry.path)
        elif file_type == 'markdown' and ext in SUPPORTED_MD_EXTENSIONS:
            files.append(entry.path)
        elif file_type == 'all' and ext in (SUPPORTED_PDF_EXTENSIONS | SUPPORTED_MD_EXTENSIONS):
            files.append(entry.path)
    return sorted(files)


def output_path_for(input_path, output_dir):
    """Return the output JSON path for a given input file."""
    name = os.path.splitext(os.path.basename(input_path))[0]
    return os.path.join(output_dir, f'{name}_structure.json')


def is_already_processed(input_path, output_dir):
    """Check if a file has already been processed (output exists and is newer)."""
    out = output_path_for(input_path, output_dir)
    if not os.path.exists(out):
        return False
    return os.path.getmtime(out) >= os.path.getmtime(input_path)


def process_pdf(path, opt):
    """Process a single PDF file."""
    return page_index_main(path, opt)


def process_markdown(path, opt):
    """Process a single Markdown file."""
    return asyncio.run(md_to_tree(
        md_path=path,
        if_thinning=False,
        min_token_threshold=5000,
        if_add_node_summary=opt.if_add_node_summary,
        summary_token_threshold=200,
        model=opt.model,
        if_add_doc_description=opt.if_add_doc_description,
        if_add_node_text=opt.if_add_node_text,
        if_add_node_id=opt.if_add_node_id,
    ))


def process_file(path, opt, output_dir):
    """Process a single file and save the result. Returns True on success."""
    ext = os.path.splitext(path)[1].lower()
    filename = os.path.basename(path)
    out_file = output_path_for(path, output_dir)

    print(f'[PageIndex] Processing: {filename}')
    try:
        if ext in SUPPORTED_PDF_EXTENSIONS:
            result = process_pdf(path, opt)
        elif ext in SUPPORTED_MD_EXTENSIONS:
            result = process_markdown(path, opt)
        else:
            print(f'[PageIndex] Skipping unsupported file: {filename}')
            return False

        os.makedirs(output_dir, exist_ok=True)
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f'[PageIndex] Done: {filename} -> {out_file}')
        return True

    except Exception as e:
        print(f'[PageIndex] Error processing {filename}: {e}')
        return False


def run_batch(directory, opt, output_dir, file_type='all'):
    """Batch process all files in a directory."""
    files = find_files(directory, file_type)
    if not files:
        print(f'[PageIndex] No supported files found in {directory}')
        return

    print(f'[PageIndex] Found {len(files)} file(s) to process')
    success, failed = 0, 0

    for path in files:
        if is_already_processed(path, output_dir):
            print(f'[PageIndex] Skipping (already processed): {os.path.basename(path)}')
            continue
        if process_file(path, opt, output_dir):
            success += 1
        else:
            failed += 1

    print(f'[PageIndex] Batch complete: {success} succeeded, {failed} failed')


def run_watch(directory, opt, output_dir, interval, file_type='all'):
    """Watch a directory and process new/modified files."""
    print(f'[PageIndex] Watching {directory} (poll every {interval}s, Ctrl+C to stop)')

    # Track what we've already processed
    processed = {}
    for path in find_files(directory, file_type):
        if is_already_processed(path, output_dir):
            processed[path] = os.path.getmtime(path)

    running = True

    def handle_signal(sig, frame):
        nonlocal running
        print('\n[PageIndex] Shutting down...')
        running = False

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    while running:
        files = find_files(directory, file_type)
        for path in files:
            if not running:
                break
            mtime = os.path.getmtime(path)
            if path in processed and processed[path] >= mtime:
                continue

            if process_file(path, opt, output_dir):
                processed[path] = mtime

        # Sleep in small increments so we can respond to signals quickly
        for _ in range(int(interval)):
            if not running:
                break
            time.sleep(1)

    print('[PageIndex] Stopped.')


def build_opt(args):
    """Build the options namespace from CLI args."""
    config_loader = ConfigLoader()
    user_opt = {
        'model': args.model,
        'if_add_node_summary': args.if_add_node_summary,
        'if_add_doc_description': args.if_add_doc_description,
        'if_add_node_text': args.if_add_node_text,
        'if_add_node_id': args.if_add_node_id,
    }
    return config_loader.load(user_opt)


def main():
    parser = argparse.ArgumentParser(
        description='PageIndex Autonomous Mode - batch process or watch a directory'
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--watch', metavar='DIR',
                      help='Watch a directory for new/modified files (runs continuously)')
    mode.add_argument('--batch', metavar='DIR',
                      help='Batch process all files in a directory and exit')

    parser.add_argument('--output', type=str, default='./results',
                        help='Output directory for results (default: ./results)')
    parser.add_argument('--interval', type=int, default=30,
                        help='Poll interval in seconds for watch mode (default: 30)')
    parser.add_argument('--file-type', choices=['all', 'pdf', 'markdown'], default='all',
                        help='File types to process (default: all)')

    # Model and processing options
    parser.add_argument('--model', type=str, default='gpt-4o-2024-11-20',
                        help='Model to use (default: gpt-4o-2024-11-20)')
    parser.add_argument('--if-add-node-id', type=str, default='yes')
    parser.add_argument('--if-add-node-summary', type=str, default='yes')
    parser.add_argument('--if-add-doc-description', type=str, default='no')
    parser.add_argument('--if-add-node-text', type=str, default='no')

    args = parser.parse_args()

    opt = build_opt(args)

    if args.watch:
        directory = args.watch
        if not os.path.isdir(directory):
            print(f'Error: {directory} is not a directory')
            sys.exit(1)
        run_watch(directory, opt, args.output, args.interval, args.file_type)

    elif args.batch:
        directory = args.batch
        if not os.path.isdir(directory):
            print(f'Error: {directory} is not a directory')
            sys.exit(1)
        run_batch(directory, opt, args.output, args.file_type)


if __name__ == '__main__':
    main()
