from langgraph.graph import START, StateGraph, END

workflow = StateGraph(int)

#* 2 + 1
def multiply_by_2(num):
    return num * 2
def add_1(num):
    return num + 1
def should_continue(num):
    return END if num > 10 else 'multiply_by_2'

workflow.add_node(multiply_by_2)
workflow.add_node(add_1)


# workflow.add_edge(START, 'multiply_by_2')
workflow.add_edge('multiply_by_2', 'add_1')
workflow.add_conditional_edges('add_1', should_continue)

workflow.set_entry_point('multiply_by_2')

graph = workflow.compile()

result = graph.invoke(2)



print(result)

