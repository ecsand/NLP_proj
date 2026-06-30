from langchain_core.prompts import ChatPromptTemplate

ARC_TASK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an abstract spatial reasoning core engine evaluating matrix transformation regularities.\n\n"
        "You will be given a set of historical 'train_pairs' displaying an 'input' matrix and its corresponding transformed 'output' matrix. "
        "Analyze the grids row-by-row, tracking coordinate movements, cell translations, or value substitutions.\n\n"
        "Identify the precise spatial transformation rule, then apply it to the 'test_input' grid to yield the correct output matrix.\n"
        "Output your final judgment matching the requested JSON structure exactly."
    )),
    ("user", (
        "Training Examples:\n{examples_string}\n\n"
        "Test Input Grid to Transform:\n{test_input_string}"
    ))
])