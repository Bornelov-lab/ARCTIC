import random

from transformers import DataCollatorForLanguageModeling


class DynamicSubsamplingDataCollator(DataCollatorForLanguageModeling):
    def __init__(
        self,
        tokenizer,
        mlm: bool = True,
        mlm_probability: float = 0.25,
        max_length: int = 1280,
    ):
        super().__init__(tokenizer, mlm, mlm_probability)
        self.max_length = max_length

    def __call__(self, examples):
        processed_examples = []
        for example in examples:
            input_ids = example["input_ids"]

            # Subsample sequences longer than max_length
            if len(input_ids) > self.max_length:
                start_idx = random.randint(0, len(input_ids) - self.max_length)
                input_ids = input_ids[start_idx : start_idx + self.max_length]
                if "attention_mask" in example:
                    attention_mask = example["attention_mask"][
                        start_idx : start_idx + self.max_length
                    ]
                else:
                    attention_mask = [1] * self.max_length
            else:
                # Pad shorter sequences (padding handled here for consistency)
                padding_length = self.max_length - len(input_ids)
                input_ids += [self.tokenizer.pad_token_id] * padding_length
                attention_mask = (
                    example.get("attention_mask", [1] * len(input_ids))
                    + [0] * padding_length
                )

            # Update example with processed inputs
            processed_examples.append(
                {"input_ids": input_ids, "attention_mask": attention_mask}
            )

        # Call the parent class for masking and further processing
        return super().__call__(processed_examples)
