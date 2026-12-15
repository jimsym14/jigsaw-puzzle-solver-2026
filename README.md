# Lost in Pieces: jigsaw puzzle solver

Give it an image, it cuts it into square tiles, shuffles and rotates them, and then tries to put the picture back together.

Built for the Image Analysis course at the University of Piraeus.

| Shuffled | Solved |
| --- | --- |
| ![Shuffled puzzle](results/I2/Stage_1_Shuffling/shuffled_puzzle.jpg) | ![Solved puzzle](results/I2/Stage_3_Solving/solved_puzzle.jpg) |

## How it works

1. **Shuffle:** crop the image, split it into a grid, shuffle and rotate every tile.
2. **Describe each tile:** colour, texture, edge and local features, plus deep features from a pretrained ResNet-18.
3. **Solve:** score how well every pair of edges fits, then build the puzzle with a greedy search from several starting tiles and clean it up with local swaps.
4. **Ablation (optional):** run the solver with different feature sets to see which ones actually help.

## Results

- 6 of 7 test images: 100% correct placement, rotation and neighbours.
- `egg.jpg`: 16.7% placement. The image is mostly smooth with very little detail along the tile edges, so there isn't much to match on. The report goes into why.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py --image I2.jpg --seed 42     # one image
python main.py --all --seed 42              # every image in images_input/
python ablation.py --image egg.jpg --seed 42
python gui.py                               # simple desktop GUI
```

Results are saved in `results/<image>/`, one folder per stage.

Replay the recorded I2 reconstruction in the [interactive browser demo](demo/). The demo uses the actual Stage 1 shuffled output and Stage 3 solver result.

The full write-up (in Greek) is in [report/report.pdf](report/report.pdf).
