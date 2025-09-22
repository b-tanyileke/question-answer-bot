

# import necessary modules
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
from preprocess import preprocess_function

def main():
    # load ms marco v2 
    datasets = load_dataset("ms_marco", "v2.1")

    # select a subset of the data for faster training locally.
    # can be skipped if device in use can handle computations with complete dataset
    small_train = datasets["train"].select(range(20000))
    small_val = datasets["validation"].select(range(3000))

    # use t5-small for fast processing
    model_name = "t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # tokenizer training and validation sets
    tokenized_train = small_train.map(preprocess_function, batched=True, 
                                    remove_columns=small_train.column_names)
    tokenized_val = small_val.map(preprocess_function, batched=True, 
                                remove_columns=small_val.column_names)

    # set training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir="./t5_qa_msmarco",
        eval_strategy="steps",
        eval_steps=2000,
        save_steps=2000,
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        weight_decay=0.01,
        save_total_limit=2,
        logging_steps=500,
        predict_with_generate=True,
        generation_max_length=64,   
        fp16=True,                 
    )

    # define trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        # compute_metrics=compute_metrics, 
    )

    # train model
    trainer.train()

    # save model and tokenizer locally. 
    trainer.save_model("./t5_qa_finetuned")
    tokenizer.save_pretrained("./t5_qa_finetuned")

if __name__ == "__main__":
    main()
