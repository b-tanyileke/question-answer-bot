""" Preprocessing function for MS Marco v2.1 dataset"""

def preprocess_function(examples, tokenizer):
    """ 
    Preprocesses data to form inputs in model expected format and tokenizer these inputs

    Args:
        examples (dict): A batch of dataset entries (dict of lists when batched=True).
        tokenizer : Tokenizer used

    Returns:
        optuna.Study object with results
    """
    inputs = []
    labels = []

    # iterate over queries, passages (context), and answers
    for query, passages, answer_list in zip(examples["query"], examples["passages"], examples["answers"]):
        # Using the first passage for simplicity
        context = passages["passage_text"][0]
        # model expects inputs to contain questions and context passed together
        inputs.append(f"question: {query} context: {context}")

        # Take the first answer if available, else empty string
        labels.append(answer_list[0] if len(answer_list) > 0 else "")

    model_inputs = tokenizer(inputs, max_length=512, truncation=True, 
                             padding="max_length", text_target=labels)
    return model_inputs
