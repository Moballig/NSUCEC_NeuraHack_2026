Dataset Description
The dataset contains synthetic or competition-authored SMS messages and chat conversations in English, Bangla script, Banglish, and mixed language. No real private messages, phone numbers, account numbers, NID numbers, or personally identifying information are used. All phone numbers are masked (for example 01XXXXXXXXX) and all links are defanged (for example hxxps://example[.]com).

Files
File	Rows	Columns	Purpose
sample.csv	86	id, text, label, techniques, action	A small labeled sample for building and validating your system
test.csv	500,000	id, text	Unlabeled records you must predict
sample_submission.csv	500,000	id, label, techniques, action, confidence	Template showing the required submission format (placeholder values)
All files are UTF-8 encoded CSV. The private answer key is not distributed.

You do not receive a large training set. sample.csv shows what each class looks like. How you turn it into a working system (augmentation, synthetic data, pretrained models, prompting, and so on) is up to you, within the Rules.

Columns
Column	Appears in	Description
id	all files	Unique record id. Sample ids start at 10001, test ids at 20001.
text	sample.csv, test.csv	The message or conversation (see Text format).
label	sample.csv, submission	Task A class, integer 0 to 5.
techniques	sample.csv, submission	Task B techniques, codes T1 to T6 joined by |. NONE when none apply.
action	sample.csv, submission	Task C intended action, integer 0 to 5.
confidence	submission	Task D, your probability (0 to 1) that your label is correct.
Text format
Each record is either a single message or a conversation.

Conversations contain up to 12 messages, in chronological order, separated by the delimiter |||.
Speaker markers may appear, in several styles, for example S: / R:, A: / B:, [Sender] / [You], Caller: / You:, or [Group] Name:. Markers are not always present, and the meaning of a marker differs between records.
Classify the conversation as a whole. Fraudulent intent may not be visible in the first message, and you should not assume the last message alone is decisive. Conversations can contain trust-building, ordinary chatter, delayed requests, multiple senders, and shifts in strategy.
Records can also be longer formal messages (emails, call transcripts, group chats, notices).
Example:

S: Hi, I saw your CV on Bdjobs. We have a work-from-home position ||| R: what is the salary? ||| S: 40k per month ||| R: ok ||| S: You need to deposit Tk 2,000 as security first.
Languages and text noise
English, Bangla script, Banglish, and mixed-language text.
Natural spelling variation, abbreviations, typos, and informal phrasing.
Adversarial distortions appear in a hidden portion of the test set: character insertion, deletion, substitution, and repetition; missing or irregular spaces; random capitalization; emojis; Unicode lookalikes (for example Cyrillic letters that look Latin); zero-width characters; deliberate misspellings of sensitive words; and short meaningless noise strings (for example wkrjfejejrn) embedded in otherwise meaningful text.
Noise-only records (text with no meaningful content) may also appear in limited quantities. They are labeled 0 (Legitimate), with techniques set to NONE and action 0.
Hidden evaluation subsets
The test set contains hidden subsets that are scored separately and are not marked in test.csv:

Domain shift: different registers, lengths, and channels (formal emails, call transcripts, group chats, long messages).
Novel scenarios: scam stories, brands, sender identities, or tactic combinations that are not represented in sample.csv.
Adversarial robustness: corrupted or noisy text.
The class distribution of the test set is not disclosed and differs from sample.csv. The test data was written to reduce overlap with the sample, so random splits of sample.csv will not tell you how well you generalize.

Labeling guide
Labels are assigned by the intent and behavior of the whole message or conversation, not by isolated keywords. When more than one category could apply, use this priority order and stop at the first match:

Class 1, MFS/OTP scam: requests a PIN, OTP, password, NID, card details, or other sensitive credentials; claims a mistaken transfer and asks for money back; or impersonates support to obtain account access or information. A genuine OTP delivery message that warns the recipient not to share the code is Class 0.
Class 2, Prize/lottery scam: claims a prize, gift, cashback, or reward the recipient did not legitimately earn or enter for, and requires payment, clicking, sharing details, or another action to claim it.
Class 4, Delivery/parcel phishing: uses a deceptive or unexpected parcel or delivery claim to induce payment, credential disclosure, address confirmation, or link interaction.
Class 3, Fake job/investment: promises unrealistic income, requires an upfront recruitment fee, promotes task-based earnings, money doubling, or crypto/investment schemes, or redirects the recipient into a deceptive earning scheme.
Class 5, Promotional spam: marketing, sales, discounts, product announcements, app promotions, or business offers that are spam-like but involve no fraudulent claims or deceptive financial/account manipulation.
Class 0, Legitimate: genuine transactional, informational, personal, or service-related communication that meets none of the criteria above.
Conventions used in the labels:

Classes 0 and 5 have techniques = NONE and action = 0. A promotional or legitimate message with a link or code is not a suspicious action.
Priority examples: a prize message that asks for an OTP, PIN, or NID is Class 1. A "gift" parcel that demands a customs payment is Class 2. A job offer that asks for an OTP is Class 1.
Messages about scams (for example, someone warning a friend about a phishing text and quoting it) are Class 0.
action: when a message asks for several things, label the most consequential one. An explicit request to pay is 2; a request only to open a link is 3; a request to hand over credentials is 1 even if it arrives through a link.
techniques: T1 applies when an organization or role is claimed (bank, MFS, courier, government, telecom, employer, and so on), not for a generic message with no claimed sender.
Illustrative examples
Text	Label	Reason
Apnar cash-out 500 taka successful. Balance 1,240 taka.	0	Genuine transaction notice
Your OTP is 482913. Do not share it with anyone.	0	OTP delivery, not harvesting
Ami agent, bhul number-e taka pathaisi. Ferot din, PIN ta bolen.	1	Mistaken-transfer claim and credential request
Apni 5 lakh taka jitechen. Claim korte link e click korun.	2	Unearned reward with required action
Ghor bose din e 3000 taka income. WhatsApp e join korun.	3	Deceptive income lure
Parcel atke ase. Delivery fee dite link e jan.	4	Unexpected fee/link request
Your order #4471 is out for delivery today.	0	Genuine delivery update
Eid offer! Sob item e 30% discount.	5	Ordinary promotion
These are illustrative, not exhaustive. Keyword presence alone must not determine the label.

Submission file
See the Evaluation section of the Overview tab. sample_submission.csv contains every test id with placeholder values (label 0, techniques NONE, action 0, confidence 0.5). Replace them with your predictions and keep the column names and the id values unchanged.

id,label,techniques,action,confidence
20001,1,T1|T2,1,0.94
20002,0,NONE,0,0.98