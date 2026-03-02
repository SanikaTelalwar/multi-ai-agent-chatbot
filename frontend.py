import streamlit as st
from app import graph

st.set_page_config(page_title="Multi AI Agent Chatbot", page_icon="🤖")

st.title("🤖 Multi-AI Agent Chatbot")
st.write("Ask any question. AI will automatically choose the best agent.")

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

role = st.selectbox(
    "Select your role",
    ["Student", "Software Engineer", "Fresher"]
)

question = st.text_area(
    "Enter your question",
    placeholder="Example: Explain DBMS in simple words"
)

if st.button("Ask AI"):
    if question.strip() == "":
        st.warning("Please enter a question")
    else:
        with st.spinner("AI is thinking..."):
            result = graph.invoke({
                "role": role,
                "question": question
            })

        st.session_state.chat_history.append({
            "question": question,
            "answer": result["answer"]
        })

st.markdown("---")
st.subheader("💬 Chat History")

for chat in st.session_state.chat_history:
    st.markdown(f"**🧑 You:** {chat['question']}")
    st.markdown(f"**🤖 AI:** {chat['answer']}")
    st.markdown("---")