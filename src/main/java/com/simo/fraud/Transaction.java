package com.simo.fraud;

/**
 * A card transaction described by the signals a fraud team would look at.
 *
 * @param amount            value in pounds
 * @param hourOfDay         0-23, local time of the purchase
 * @param distanceFromHomeKm how far the purchase happened from the cardholder's home
 * @param merchantRisk      0 (trusted) to 1 (high-risk merchant category)
 * @param online            card-not-present purchase
 * @param txLastHour        number of purchases on the card in the previous hour
 * @param fraud             known label (used for training and evaluation)
 * @throws IllegalArgumentException if a value is impossible: a negative or non-finite amount or
 *         distance, an hour outside 0-23, a merchant risk outside 0-1, or a negative count. Such a
 *         record would otherwise turn into a NaN feature, score NaN and never be flagged.
 */
public record Transaction(double amount, int hourOfDay, double distanceFromHomeKm, double merchantRisk,
                          boolean online, int txLastHour, boolean fraud) {

    public Transaction {
        if (!(amount >= 0 && Double.isFinite(amount))) {
            throw new IllegalArgumentException("amount must be zero or more, got " + amount);
        }
        if (hourOfDay < 0 || hourOfDay > 23) {
            throw new IllegalArgumentException("hour of day must be 0-23, got " + hourOfDay);
        }
        if (!(distanceFromHomeKm >= 0 && Double.isFinite(distanceFromHomeKm))) {
            throw new IllegalArgumentException("distance from home must be zero or more, got " + distanceFromHomeKm);
        }
        if (!(merchantRisk >= 0 && merchantRisk <= 1)) {
            throw new IllegalArgumentException("merchant risk must be between 0 and 1, got " + merchantRisk);
        }
        if (txLastHour < 0) {
            throw new IllegalArgumentException("purchases in the last hour can't be negative, got " + txLastHour);
        }
    }

    public static final String[] FEATURES = {
        "log amount", "night time", "log distance", "merchant risk", "online", "tx last hour"
    };

    /** Turns the raw transaction into the numeric features the model uses. */
    public double[] features() {
        boolean night = hourOfDay < 6 || hourOfDay >= 23;
        return new double[] {
            Math.log1p(amount),
            night ? 1 : 0,
            Math.log1p(distanceFromHomeKm),
            merchantRisk,
            online ? 1 : 0,
            txLastHour
        };
    }
}
