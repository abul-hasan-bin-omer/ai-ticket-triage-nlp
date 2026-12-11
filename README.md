# AI Ticket Triage: Reading Support Tickets with NLP

An NLP project that reads the text of IT support tickets and predicts their category (for automatic routing) and priority.

## Why this matters
Support teams spend time reading and routing every ticket by hand. A model that reads the description and sends it to the right team saves time and speeds up resolution.

## Key findings
- Category prediction from text alone reached about **92% accuracy**. Each category has its own keywords (for example "server" and "disk" for Server, "outlook" and "mailbox" for Email).
- Priority prediction reached about **56% accuracy**, against about 39% for always guessing the most common priority. The same words appear in High, Medium and Low tickets, so text alone is not enough.
- Vague tickets such as "something is not working" get low model confidence (around 26%). These should be sent to a human, not auto-routed.

![Top words by category](top_words_by_category.png)

## Recommendations
- Auto-route tickets only when model confidence is above a set threshold (for example 50%). Send the rest to a person.
- Add non-text inputs to improve priority prediction, such as client, number of users affected and time raised.
- Retrain regularly as new kinds of tickets appear.

## Method
1. Created a practice dataset of 1,500 tickets with written descriptions
2. Explored category and priority mix and the most common words per category
3. Converted text to numbers with TF-IDF
4. Trained logistic regression models for category and priority
5. Tested on unseen tickets and checked model confidence

## Note
The data is synthetic, built for practice. The same approach can be rerun on real ticket data.

## Tools
Python, pandas, scikit-learn (TF-IDF, logistic regression), matplotlib
