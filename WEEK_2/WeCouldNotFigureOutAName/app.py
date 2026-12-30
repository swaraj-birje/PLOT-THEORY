import streamlit as st
from search import tfidf_search, semantic_search

st.title('News Search Engine', text_alignment='center')

with st.form(key='search_form', clear_on_submit=True):
    query = st.text_input('Enter a query to find relevant news:', '')
    method = st.radio('Please choose the method you want to use for retrieving news:', ('TF-IDF', 'Transformer'))
    submit_button = st.form_submit_button('Submit')

query = query.strip()

if query:
    st.write(f'You have entered the query: "{query}"')
    if method == 'TF-IDF':
            articles = tfidf_search(query, k=5)
            st.write(f'Based on the selected TF-IDF method here are {len(articles)} related news articles:')

            for i in range(len(articles)):
                  preview = articles.iloc[i]['Text'].removeprefix(articles.iloc[i]['Title'] + ". ")
                  preview = preview + '...'
                  with st.container(border = True):
                        st.write(
                                f'''{i+1}. **{articles.iloc[i]['Title']}**
                                \nCategory: {articles.iloc[i]['Category']}
                                \nSimilarity Score: {articles.iloc[i]['Score']:.3f}
                                \n{preview}\n
                                '''
                                )     
                        st.link_button('Read more', articles.iloc[i]['Link'])     
    elif method == 'Transformer':
            articles = semantic_search(query, k=5)
            st.write(f'Based on the selected Transformer method here are {len(articles)} related news articles:')
            for i in range(len(articles)):
                preview = articles.iloc[i]['Text'].removeprefix(articles.iloc[i]['Title'] + ". ")
                preview = preview + '...'
                with st.container(border = True):
                        st.write(
                        f'''{i+1}. **{articles.iloc[i]['Title']}**
                        \nCategory: {articles.iloc[i]['Category']}
                        \nSimilarity Score: {articles.iloc[i]['Score']:.3f}
                        \n{preview}\n
                        '''
                        )     
                        st.link_button('Read more', articles.iloc[i]['Link'])     
elif submit_button:
        st.warning('Please enter a query to search for news.')