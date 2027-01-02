// Every text goes in with textContent, so a ticket can never add HTML to the page.

const TEAMS = {
  BILLING: ["الحسابات", "Billing"],
  DELIVERY: ["التوصيل", "Delivery"],
  RETURNS: ["المرتجعات", "Returns"],
  PRODUCT: ["المنتجات", "Product"],
  OTHER: ["أخرى", "Other"],
};
const URGENCIES = { LOW: ["منخفض", "Low"], NORMAL: ["عادي", "Normal"], HIGH: ["عالي", "High"] };
const PAYMENTS = { card: ["كارت", "Card"], cash_on_delivery: ["كاش عند الاستلام", "Cash on delivery"] };
const STATES = {
  preparing: ["بيتجهز", "Preparing"],
  on_the_way: ["في الطريق", "On the way"],
  delivered: ["وصل", "Delivered"],
  returned: ["المنتج رجع للمتجر", "Item returned"],
  refunded: ["المبلغ اترد", "Refunded"],
};
const NOT_DELIVERED = ["لسه ما وصلش", "Not yet"];
const NEVER_DELIVERED = ["ما وصلش", "Not delivered"];
const NO_AGREED_DATE = ["مفيش", "None"];
const NO_ORDER = "من غير أوردر (No order)";
const DO_THIS_NOW = { text: "المطلوب دلوقتي", english: "Do this now" };
const NO_DANGER = { text: "قريت الرسالة ومفيش خطر", english: "I read the message and there is no danger" };
const POSSIBLE = ["السياسات الممكنة", "Possible policies"];
const PICK_ANOTHER = ["السياسات الممكنة، لاختيار سياسة تانية", "Possible policies, to pick another one"];
const ALREADY_USED = { text: "الرد الحالي مبني على السياسة دي.", english: "The reply already uses this policy." };
const COPIED = { text: "الرد اتنسخ.", english: "The reply was copied." };
const COPY_REFUSED = { text: "المتصفح رفض النسخ. النص متحدد دلوقتي، وينفع نسخه بـ Ctrl+C.", english: "The browser refused. The text is selected, so press Ctrl+C." };

const SERVER_DOWN = "البرنامج مش شغال على الكمبيوتر ده. محتاج يتشغل من جديد، وبعدها تتفتح الصفحة تاني.";
const TICKET_REFUSED = "الرسالة فاضية أو فيها رموز مش مقروءة. محتاجة تتنسخ من جديد.";
const POLICY_REFUSED = "السياسة دي مبقتش ممكنة للأوردر ده. زرار «اكتب مسودة الرد» بيعمل مسودة جديدة.";
const SAFE = "SAFE"; // picking this store policy is the same as the danger button

// Arabic words with Western digits, as in the replies.
const money = new Intl.NumberFormat("ar-EG-u-nu-latn");
const calendar = new Intl.DateTimeFormat("ar-EG-u-nu-latn", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

const byId = (id) => document.getElementById(id);
// The no-break space keeps an amount on one line next to a long item name.
const pounds = (amount) => `${money.format(amount)}\u00a0جنيه`;
const inWords = (isoDate) => calendar.format(new Date(isoDate));
const limitInWords = ({ name, last_day: lastDay, passed }) =>
  passed ? `مدة ${name} خلصت. آخر يوم كان ${inWords(lastDay)}.` : `مدة ${name} لحد ${inWords(lastDay)}.`;

const form = byId("ticket-form");
const ticket = byId("ticket");
const orderNumber = byId("order-number");
const button = form.querySelector("button");
const reportDanger = byId("report-danger");
const reply = byId("reply");
const replaceEdits = byId("replace-edits");

let orders = new Map();
let latestQuestion = 0;
// What the draft on the page belongs to. A new question starts without any correction.
let corrections = {};
let shown = { ticket: "", order: "", reply: "" };
let answerQuestion = () => {};

function english(text) {
  const small = document.createElement("small");
  small.lang = "en";
  small.dir = "ltr";
  small.textContent = text;
  return small;
}

function setBilingual(id, [arabic, translation]) {
  byId(id).replaceChildren(arabic, " ", english(translation));
}

function fillList(id, children) {
  byId(id).replaceChildren(...children.map((content) => {
    const item = document.createElement("li");
    item.append(...content);
    return item;
  }));
}

function setDate(id, isoDate, whenMissing) {
  if (isoDate) byId(id).textContent = inWords(isoDate);
  else setBilingual(id, whenMissing);
}

function orderOption(order) {
  // An option cannot hold <bdi>, so invisible isolation marks keep a Latin item name in place.
  const items = order.items.map((item) => `\u2068${item.name}\u2069`).join(" و");
  return new Option(`${order.number}: ${items}`, order.number);
}

function showOrder(order) {
  byId("order").hidden = !order;
  if (!order) return;
  byId("order-heading").textContent = order.number;
  fillList("order-items", order.items.map((item) => {
    const name = document.createElement("bdi");
    name.append(item.name, " ", english(item.english));
    return [name, pounds(item.price_egp)];
  }));
  byId("order-total").textContent = pounds(order.total_egp);
  setBilingual("order-payment", PAYMENTS[order.payment]);
  byId("order-paid-twice").hidden = !order.paid_twice;
  setBilingual("order-state", STATES[order.state]);
  setDate("order-ordered", order.ordered_on);
  setDate("order-agreed", order.agreed_on, NO_AGREED_DATE);
  setDate("order-delivered", order.delivered_on, order.refunded_on ? NEVER_DELIVERED : NOT_DELIVERED);
  byId("order-return").hidden = !order.returned_on;
  if (order.returned_on) setDate("order-returned", order.returned_on);
  byId("order-refund").hidden = !order.refunded_on;
  if (order.refunded_on) setDate("order-refunded", order.refunded_on);
}

function paragraph(text, className) {
  const line = document.createElement("p");
  line.className = className;
  line.textContent = text;
  return line;
}

function englishParagraph(text) {
  const line = paragraph(text, "english");
  line.lang = "en";
  line.dir = "ltr";
  return line;
}

function policyWithLimits(policy, limits) {
  const id = document.createElement("strong");
  id.dir = "ltr";
  id.textContent = policy.id;
  return [id, paragraph(policy.text, ""), ...limits, englishParagraph(policy.english)];
}

function smallButton(content, whenClicked) {
  const small = document.createElement("button");
  small.type = "button";
  small.className = "small-button";
  small.append(...content);
  small.addEventListener("click", whenClicked);
  return small;
}

function possiblePolicy(policy) {
  return policyWithLimits(policy, policy.time_limits.map((limit) => paragraph(limitInWords(limit), "limit")));
}

function pickButton({ id }) {
  const name = document.createElement("bdi");
  name.textContent = id;
  // The team stays, because it says who handles the ticket. The policy alone decides the reply.
  return smallButton(["الرد بالسياسة ", name, " ", english("Use this policy")],
    () => correct(id === SAFE ? { danger: true, no_danger: false } : { policy: id }));
}

function alreadyUsed() {
  const line = paragraph("", "hint");
  line.append(...bilingualLine(ALREADY_USED));
  return line;
}

function timeUsed(limit) {
  const bar = document.createElement("progress");
  bar.max = limit.days;
  bar.value = limit.days_used;
  bar.ariaHidden = "true"; // the sentence above it says the same
  return [paragraph(`${limitInWords(limit)} الأيام اللي فاتت: ${limit.days_used} من ${limit.days}.`, "limit"), bar];
}

function citedPolicy(policy) {
  // A limit that has passed is already stated above the policies.
  const open = policy.time_limits.filter((limit) => !limit.passed);
  return [...policyWithLimits(policy, open.flatMap(timeUsed)), englishParagraph(`Source: ${policy.source.reference}`)];
}

function showNote(id, note) {
  byId(id).hidden = !note;
  byId(id).replaceChildren(...(note ? bilingualLine(note) : []));
}

function showTeam({ team, sorted_team: sortedTeam }) {
  setBilingual("team", TEAMS[team]);
  showNote("team-changed", sortedTeam && {
    text: `موظف الدعم غيّر الفريق. التصنيف كان: ${TEAMS[sortedTeam][0]}.`,
    english: `Changed by the support agent. The sorting said ${TEAMS[sortedTeam][1]}.`,
  });
  byId("change-team").open = false;
  // Another team means another reply, so a policy that was picked for the first team is dropped.
  byId("other-teams").replaceChildren(...Object.keys(TEAMS).filter((other) => other !== team).map((other) =>
    smallButton(bilingualLine({ text: TEAMS[other][0], english: TEAMS[other][1] }), () => correct({ team: other, policy: null }))));
}

function showPicked({ picked_policy: picked }) {
  showNote("picked", picked && {
    text: `موظف الدعم اختار السياسة \u2068${picked}\u2069.`, english: `The support agent picked ${picked}.`,
  });
  showNote("picked-first", picked && {
    text: `موظف الدعم اختار السياسة \u2068${picked}\u2069، لكن السياسة بتختلف من منتج للتاني في الأوردر ده.`,
    english: `The support agent picked ${picked}, but the items of this order have different policies.`,
  });
}

function showCitedPolicies({ cited_policies: policies, missing_information: missing }) {
  byId("policy").hidden = policies.length === 0;
  byId("ask-first").hidden = policies.length > 0 || missing.length === 0;
  byId("no-policy").hidden = policies.length > 0 || missing.length > 0;
  fillList("cited-policies", policies.map(citedPolicy));
}

function showPossiblePolicies({ possible_policies: policies, cited_policies: cited }, danger) {
  byId("possible").hidden = false;
  byId("pick-policy").open = false;
  // In danger nothing can be picked, because the customer always gets the safety reply.
  setBilingual("possible-title", danger ? POSSIBLE : PICK_ANOTHER);
  const onlyCited = cited.length === 1 ? cited[0].id : null;
  fillList("possible-policies", policies.map((policy) => [
    ...possiblePolicy(policy), ...(danger ? [] : [policy.id === onlyCited ? alreadyUsed() : pickButton(policy)])]));
  const passed = policies.flatMap((policy) => policy.time_limits).filter((limit) => limit.passed);
  byId("passed").hidden = passed.length === 0;
  // Two policies can share a time limit, and it is stated once.
  const byName = new Map(passed.map((limit) => [limit.name, limit]));
  fillList("passed-limits", [...byName.values()].map((limit) => [limitInWords(limit), " ", english(limit.english)]));
}

const bilingualLine = ({ text, english: translation }) => [text, " ", english(translation)];

function bulletList(tag, texts) {
  const list = document.createElement(tag);
  list.append(...texts.map((text) => {
    const item = document.createElement("li");
    item.append(...bilingualLine(text));
    return item;
  }));
  return list;
}

function strongWarning({ title, english: translation, reasons }, steps) {
  const section = document.createElement("section");
  section.className = "sheet strong-warning";
  const heading = document.createElement("h2");
  heading.tabIndex = -1;
  const sign = document.createElement("span");
  sign.ariaHidden = "true"; // the title says the same
  sign.textContent = "\u26a0\ufe0e ";
  heading.append(sign, ...bilingualLine({ text: title, english: translation }));
  section.append(heading, bulletList("ul", reasons));
  if (steps.length > 0) {
    const stepsTitle = document.createElement("h3");
    stepsTitle.append(...bilingualLine(DO_THIS_NOW));
    // The only step that switches the safety reply off.
    const noDanger = smallButton(bilingualLine(NO_DANGER), () => correct({ danger: false, no_danger: true }));
    section.append(stepsTitle, bulletList("ol", steps), noDanger);
  }
  return section;
}

function removedWarning({ title, english: translation, reasons }) {
  const section = document.createElement("section");
  section.className = "sheet removed-warning";
  const heading = document.createElement("h2");
  heading.append(...bilingualLine({ text: title, english: translation }));
  section.append(heading, bulletList("ul", reasons));
  return section;
}

// One short paragraph, because about half of all tickets get this note.
function quietNote({ title, english: translation, reasons }) {
  return bilingualLine({
    text: [`${title}.`, ...reasons.map((reason) => reason.text)].join(" "),
    english: [`${translation}.`, ...reasons.map((reason) => reason.english)].join(" "),
  });
}

// Who wrote the draft, and why a draft of the AI was refused. Without a model writer there is nothing to say.
function showOrigin({ origin }) {
  const reasons = origin?.reasons ?? [];
  showNote("origin", origin);
  byId("origin").className = reasons.length > 0 ? "changed" : "hint";
  byId("refused").hidden = reasons.length === 0;
  fillList("refused-reasons", reasons.map(bilingualLine));
}

const isDanger = ({ warnings }) => warnings.some((warning) => warning.kind === "danger");

function showWarnings({ warnings, what_to_do_now: steps }, danger) {
  const quiet = warnings.find((warning) => warning.kind === "uncertain");
  byId("warnings").replaceChildren(...warnings.filter((warning) => warning !== quiet).map((warning) =>
    warning.kind === "danger_removed" ? removedWarning(warning) : strongWarning(warning, warning.kind === "danger" ? steps : [])));
  byId("uncertain").hidden = !quiet;
  byId("uncertain").replaceChildren(...(quiet ? quietNote(quiet) : []));
  reportDanger.hidden = danger;
  if (!danger) return;
  // On a phone the warning would be below the order, so danger takes the support agent there.
  const first = byId("warnings").firstElementChild;
  first.querySelector("h2").focus();
  first.scrollIntoView({ block: "nearest" });
}

function showAnswer(answer) {
  const danger = isDanger(answer);
  // From now on only the support agent can remove the warning, also when the team is changed back.
  corrections.danger_shown ||= danger;
  shown = { ticket: ticket.value, order: orderNumber.value, reply: answer.reply };
  byId("empty").hidden = true;
  byId("draft").hidden = false;
  showTeam(answer);
  setBilingual("urgency", URGENCIES[answer.urgency]);
  byId("urgency").classList.toggle("high", answer.urgency === "HIGH");
  byId("summary").textContent = answer.summary;
  reply.value = answer.reply;
  showOrigin(answer);
  showNote("copied", null);
  byId("missing").hidden = answer.missing_information.length === 0;
  fillList("missing-items", answer.missing_information.map((item) => [item]));
  showCitedPolicies(answer);
  showPicked(answer);
  showPossiblePolicies(answer, danger);
  showWarnings(answer, danger); // last, because it can move the focus
}

// A draft belongs to one ticket and one order, so changing either removes it.
function clearAnswer() {
  latestQuestion += 1;
  corrections = {};
  byId("empty").hidden = false;
  for (const id of ["draft", "passed", "policy", "ask-first", "no-policy", "possible"]) byId(id).hidden = true;
  byId("warnings").replaceChildren();
  byId("error").textContent = "";
}

function showLength() {
  byId("ticket-length").textContent = `${ticket.value.length} من ${ticket.maxLength} حرف`;
}

function showError(text) {
  byId("error").textContent = text;
  byId("error").scrollIntoView({ block: "nearest" }); // on a phone it is far above the draft
}

// True when nothing that a person typed in the reply would be lost, or when they agree to lose it.
function mayReplaceReply() {
  if (byId("draft").hidden || reply.value === shown.reply) return Promise.resolve(true);
  replaceEdits.showModal();
  return new Promise((resolve) => { answerQuestion = resolve; });
}

function closeQuestion(agreed) {
  replaceEdits.close();
  answerQuestion(agreed);
}

// The old draft stays until the new one is here, so a failed question loses nothing.
async function askForDraft(changed) {
  latestQuestion += 1;
  const question = latestQuestion;
  byId("error").textContent = "";
  button.disabled = true;
  reply.readOnly = true; // nothing typed now would survive the answer
  try {
    const response = await fetch("/api/assist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: ticket.value, order_number: orderNumber.value || null, ...changed }),
    });
    const answer = await response.json();
    if (question !== latestQuestion) return false;
    if (!response.ok) {
      showError(answer.error.code === "policy_not_possible" ? POLICY_REFUSED : TICKET_REFUSED);
      return false;
    }
    corrections = changed;
    showAnswer(answer);
    return true;
  } catch {
    if (question === latestQuestion) showError(SERVER_DOWN);
    return false;
  } finally {
    button.disabled = false;
    reply.readOnly = false;
  }
}

async function askAgain() {
  if (await mayReplaceReply()) askForDraft({});
}

async function correct(change) {
  if (!await mayReplaceReply()) return;
  if (!await askForDraft({ ...corrections, ...change })) return;
  // The button that was used is gone now. A danger warning has already taken the focus.
  if (byId("warnings").contains(document.activeElement)) return;
  byId("draft-title").focus();
  reply.scrollIntoView({ block: "nearest" }); // on a phone the new reply would start below the screen
}

async function changeQuestion(field, before, afterChange) {
  if (await mayReplaceReply()) clearAnswer();
  else field.value = before;
  afterChange();
}

async function copyReply() {
  try {
    await navigator.clipboard.writeText(reply.value);
    showNote("copied", COPIED);
  } catch {
    reply.focus();
    reply.select();
    showNote("copied", COPY_REFUSED);
  }
}

async function start() {
  let store;
  try {
    store = await (await fetch("/api/store")).json();
  } catch {
    byId("error").textContent = SERVER_DOWN;
    return;
  }
  orders = new Map(store.orders.map((order) => [order.number, order]));
  // No order comes first, so a forgotten choice asks for the number and never uses the wrong order.
  orderNumber.replaceChildren(new Option(NO_ORDER, ""), ...store.orders.map(orderOption));
  ticket.maxLength = store.max_ticket_characters;
  showLength();
}

form.addEventListener("submit", (event) => { event.preventDefault(); askAgain(); });
reportDanger.addEventListener("click", () => correct({ danger: true, no_danger: false }));
ticket.addEventListener("input", () => changeQuestion(ticket, shown.ticket, showLength));
orderNumber.addEventListener("change", () =>
  changeQuestion(orderNumber, shown.order, () => showOrder(orders.get(orderNumber.value))));
reply.addEventListener("input", () => showNote("copied", null));
byId("copy").addEventListener("click", copyReply);
byId("keep-edits").addEventListener("click", () => closeQuestion(false));
byId("drop-edits").addEventListener("click", () => closeQuestion(true));
replaceEdits.addEventListener("cancel", () => answerQuestion(false)); // the Escape key
// Any other way of closing. The browser can report it almost a second late, when the next question is already open.
replaceEdits.addEventListener("close", () => { if (!replaceEdits.open) answerQuestion(false); });
start();
