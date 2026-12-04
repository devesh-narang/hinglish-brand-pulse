# Aspect labeling guide

One comment gets three kinds of labels:

1. **Overall sentiment**: `positive`, `neutral` or `negative`. This is how the writer feels about the brand overall.
2. **Aspects**: every topic from the list below that the comment talks about. A comment can have zero, one or several aspects.
3. **Aspect sentiment**: `positive`, `neutral` or `negative` for each aspect you tagged.

Label what the writer **means**, not the words they use. "Kya mast delivery thi, sirf 2 ghante late 🙂" is sarcasm, so it is **delivery = negative**.

## Aspects

| Aspect | Tag it when the comment is about... | Examples |
|---|---|---|
| `price` | cost, discounts, offers, coupons, value for money, "mehenga" | "itna mehenga kyun", "sale mein 999 mein mila, paisa vasool" |
| `product_quality` | the product or food itself: sound, battery, taste, skin effect, durability, fake vs original | "bass zabardast hai", "face wash se pimples ho gaye", "khana thanda aur bekar" |
| `delivery` | speed, late or missing orders, delivery partner, tracking, wrong item delivered | "1 ghante se wait kar raha hu", "delivery boy ne rude baat ki" |
| `customer_service` | support chat, call centre, refunds, replacements, complaint handling | "refund 15 din se pending", "support pe sirf bot hai" |
| `ads_campaign` | the video, ad, jingle, celebrity, influencer, the campaign idea | "ad bahut cute hai", "Ranveer ko kitna paisa diya" |
| `packaging` | box, seal, leakage, damage, tampered parcel, plastic waste | "dabba khula hua aaya", "packaging premium lagi" |
| `app_website` | app or site bugs, crashes, payment failures, UI, login, notifications | "app baar baar crash", "payment kat gaya order nahi hua" |
| `other` | about the brand but none of the above (hiring, ethics, store, general brand love/hate) | "boAt Indian brand hai, proud", "boycott" |

## Rules

* **No aspect for pure noise.** "First 🔥", "who is watching in 2026", or a comment about something other than the brand gets no aspect. It is usually `neutral` overall.
* **Questions are neutral** unless they carry a complaint. "Kya ye waterproof hai?" is product_quality = neutral. "Refund kab milega??? 10 din ho gaye" is customer_service = negative.
* **Mixed comments.** Tag each aspect with its own sentiment. For the overall label, use the sentiment the writer ends on or stresses most. "Product accha hai par delivery ne dimag kharab kar diya" is product_quality = positive, delivery = negative, overall = negative.
* **Comparison with a competitor.** Label the sentiment toward the brand on whose video the comment appears. "Swiggy isse fast hai" on a Zomato video is delivery = negative for Zomato.
* **Emojis count.** "Delivery 😡" is negative. A lone "😂" under an ad is usually ads_campaign = positive.
* **Unsure?** Pick the most likely label and tick the "unsure" box in the labeling tool. We report how many labels were unsure.

## Who labels what

* Pre-labels: written by Claude in batches in the build session, following this guide.
* Gold labels: you check at least 200 comments in `app/label_tool.py`. In "blind" mode the pre-label is hidden, so you label first without being anchored by it. This keeps the agreement number honest.
