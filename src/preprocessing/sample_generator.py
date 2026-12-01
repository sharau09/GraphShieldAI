"""
GraphShield AI
Sample Generator
"""

from pathlib import Path


class SampleGenerator:

    @staticmethod
    def create_sample(df, sample_size=100000):

        print("\nCreating development dataset...")

        if df.empty:
            raise ValueError("Cannot sample from an empty PaySim dataset.")

        actual_size = min(sample_size, len(df))
        sample = df.sample(
            n=actual_size,
            random_state=42
        )

        project_root = Path(__file__).resolve().parents[2]
        output_path = project_root / "data" / "processed" / "paysim_sample_100k.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        sample.to_csv(output_path, index=False)

        print(f"Sample saved to:\n{output_path}")

        return sample